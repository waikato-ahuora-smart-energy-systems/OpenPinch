"""Heats a stage's suction gas where its compressor would discharge wet.

The least heating that keeps the discharge dry is a kink a search cannot step
onto: it moves with every level, and a design just short of it is penalised.
So each design is costed with it, as with its duty.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from ..common.bundles import HeatPumpTargetInputs, HPRParsedState
from ..cycles.dry_discharge import dry_discharge_gas_rise
from .designs import Machine

__all__ = ["DrySuction", "Stage"]

# Stages with a smaller lift do not run (K).
_LEAST_LIFT_K = 1.0
_KEEPS_APPROACH = 1.0 - 1e-9

type Stage = tuple[str, float, float, float]


class DrySuction:
    """Sets the internal heat exchange of a machine's design vectors.

    ``stages_of(state, args)`` gives each stage's refrigerant, evaporating and
    condensing temperature (degC) and subcooling (K), in the order of the
    vector's internal heat exchangers.
    """

    def __init__(
        self,
        machine: Machine,
        stages_of: Callable[[HPRParsedState, HeatPumpTargetInputs], Iterable[Stage]],
    ) -> None:
        self.machine = machine
        self._stages_of = stages_of
        self._rises: dict[tuple[str, float, float], float] = {}

    def applied(self, x: np.ndarray) -> np.ndarray:
        """``x`` with each stage that would discharge wet heated until it does
        not, as far as its exchanger's approach allows."""
        args = self.machine.args
        rises = [
            min(self._rise(*stage[:3]), self._room(stage))
            for stage in self._stages_of(self.machine.parsed(x), args)
        ]
        if not any(rises):
            return x
        exchangers = self.machine.layout.ihx_slice
        dried = x.copy()
        dried[exchangers] = 1.0
        largest = np.asarray(self.machine.parsed(dried).dT_ihx_gas_side, dtype=float)
        shares = np.asarray(rises) / np.maximum(largest, 1e-9)
        dried[exchangers] = np.clip(np.maximum(x[exchangers], shares), 0.0, 1.0)
        return dried

    def _room(self, stage: Stage) -> float:
        """The largest rise that leaves the exchanger its approach."""
        _, evaporating, condensing, subcooling = stage
        room = condensing - evaporating - subcooling - self.machine.args.dt_hp_ihx
        return max(room, 0.0) * _KEEPS_APPROACH

    def _rise(self, refrigerant: str, evaporating: float, condensing: float) -> float:
        if condensing - evaporating < _LEAST_LIFT_K:
            return 0.0
        key = refrigerant, round(evaporating, 6), round(condensing, 6)
        rise = self._rises.get(key)
        if rise is None:
            try:
                rise = dry_discharge_gas_rise(
                    refrigerant=refrigerant,
                    T_evap=evaporating,
                    T_cond=condensing,
                    eta_comp=self.machine.args.eta_comp,
                )
            except ValueError:
                # A stage that does not solve is refused when it is costed.
                rise = 0.0
            self._rises[key] = rise
        return rise
