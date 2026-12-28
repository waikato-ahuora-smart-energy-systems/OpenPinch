"""Fixed-structure duty allocation model for heat exchanger networks.

The user fixes the network: recovery matches by stage, plus heaters and
coolers. Several utilities may serve one stream, and a utility exchanger may
sit between stages as well as at the stream end. The NLP decides only the duty
on every exchanger and the split fractions where several recovery matches share
a stream in one stage (non-isothermal mixing).

Stage and temperature conventions (0-based stages ``k = 0 .. S-1``):

* hot streams pass stages ``0 -> S-1``; cold streams pass ``S-1 -> 0``;
* ``th_in[k]``/``th_out[k]`` and ``tc_in[k]``/``tc_out[k]`` are the stream
  temperatures entering and leaving stage ``k``;
* a utility exchanger placed ``after_stage = k`` acts on its stream just after
  the stream leaves stage ``k``: a cooler between hot stages ``k`` and ``k+1``
  (``k = S-1`` is the hot stream end), a heater between cold stages ``k`` and
  ``k-1`` (``k = 0`` is the cold stream end);
* several utility exchangers at one position run in series: heaters from the
  coldest to the hottest utility, coolers from the warmest to the coldest.

Streams are described by heat-temperature profiles (``ThermalProfile``), so
segmented streams with piecewise heat capacities are handled exactly: energy
balances use ``heat(T)``, the minimum approach is enforced at segment
boundaries inside each exchanger, and reported areas are summed over
duty-aligned slices. A segmented utility keeps its profile shape and segment
prices with a free flow scale.

Objectives (all multi-period aware, weighted by period weights):

* ``"total utility"``: minimise utility duty;
* ``"utility cost"``: minimise operating cost with no area model, so each
  utility's price (segment prices for a segmented utility) decides which
  carries the load;
* ``"total area"``: minimise the sum of common exchanger areas. Each exchanger
  has one area shared by all periods; in every period it must provide at
  least the area that period needs (bypass covers any surplus);
* ``"total cost"``: minimise operating cost plus exchanger capital on the
  common areas;
* ``"rating"``: minimise operating cost with every exchanger's area fixed
  (``FixedStructureSpec.recovery_areas`` and ``utility_areas``). Every
  period's duty must fit within that area; a period needing less runs with a
  bypass.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from ._fixed_structure.equations import (
    build_fixed_structure_equations,
)
from ._fixed_structure.objective import (
    set_fixed_structure_objective,
)
from ._fixed_structure.postprocess import (
    post_process_fixed_structure,
)
from ._fixed_structure.preprocessing import (
    prepare_fixed_structure,
)
from ._fixed_structure.preprocessing import (
    utility_chains as utility_chains,
)
from ._fixed_structure.spec import (
    COOLER as COOLER,
)
from ._fixed_structure.spec import (
    FIXED_STRUCTURE_GOALS as FIXED_STRUCTURE_GOALS,
)
from ._fixed_structure.spec import (
    HEATER as HEATER,
)
from ._fixed_structure.spec import (
    ExchangerPeriodResult as ExchangerPeriodResult,
)
from ._fixed_structure.spec import (
    ExchangerResult as ExchangerResult,
)
from ._fixed_structure.spec import (
    FixedStructureSpec as FixedStructureSpec,
)
from ._fixed_structure.spec import (
    RecoveryMatch as RecoveryMatch,
)
from ._fixed_structure.spec import (
    UtilityMatch as UtilityMatch,
)
from ._fixed_structure.start import (
    initial_point as initial_point,
)
from .base import BaseHeatExchangerNetworkModel


class SolveTry(NamedTuple):
    """How one try of a solve on segmented streams is set up.

    ``margin`` (K) widens the limits of the temperatures at the boundaries
    inside an exchanger beyond their stream's own range: Ipopt can stop at a
    limit that the answer touches. ``positions_started`` starts each
    boundary's place along the duty where the start temperatures put it, not
    at 0 kW. ``area_slack`` widens an installed area by that share: a unit
    rated at its design area has no room at its cap, which Ipopt can find
    infeasible; verification accepts areas 1e-4 short.
    """

    margin: float = 0.0
    positions_started: bool = False
    area_slack: float = 1e-6


# The tries after a failed first one. Of 388 random networks rated at their
# own areas the first try missed 94; 11 are left after these.
FURTHER_TRIES = (
    SolveTry(0.05, True, 1e-6),
    SolveTry(0.5, True, 1e-5),
    SolveTry(0.5, True, 1e-4),
)


class FixedStructureModel(BaseHeatExchangerNetworkModel):
    """Duty-only NLP on a fixed network with free stream splits."""

    solve_try = SolveTry()

    def __init__(
        self,
        *,
        name: str,
        solver: str,
        solver_arrays,
        spec: FixedStructureSpec,
        minimisation_goal: str,
        default_approach: float | None = None,
        max_hot_utility: float | None = None,
        max_cold_utility: float | None = None,
        tol: float = 1e-3,
        solver_options: Mapping[str, Any] | Sequence[str] | None = None,
    ) -> None:
        if minimisation_goal not in FIXED_STRUCTURE_GOALS:
            raise ValueError(
                "fixed-structure duty optimisation supports minimisation goals "
                f"{sorted(FIXED_STRUCTURE_GOALS)}; got {minimisation_goal!r}."
            )
        self.spec = spec
        self.default_approach = default_approach
        self.max_hot_utility = max_hot_utility
        self.max_cold_utility = max_cold_utility
        super().__init__(
            name=name,
            framework="ESM",
            solver=solver,
            solver_arrays=solver_arrays,
            dTmin=float(default_approach or 1.0),
            z_restriction=None,
            min_dqda=0.0,
            minimisation_goal=minimisation_goal,
            non_isothermal_model=True,
            integers=False,
            tol=tol,
            solver_options=solver_options,
        )

    # -- construction -----------------------------------------------------

    def setup(self) -> None:
        self.set_blank_input_parameters()
        self.get_model_parameters_from_solver_arrays()
        self.set_preprocessing()
        self.set_stage_wise_superstructure()
        self.set_obj()

    def set_preprocessing(self) -> None:
        prepare_fixed_structure(self)

    def set_stage_wise_superstructure(self) -> None:
        build_fixed_structure_equations(self)

    def set_obj(self) -> None:
        set_fixed_structure_objective(self)

    def optimise(self, print_output: bool) -> None:
        """Solve the model; a solve that fails, stops at its iteration limit
        or ends at duties that no profile holds is built and tried again as
        ``FURTHER_TRIES`` says. When none converges the first that stopped at
        the limit stands."""

        limited = None
        tries = (self.solve_try, *self._further_tries())
        for this_try in tries:
            if this_try is not tries[0]:
                self.solve_try = this_try
                self.setup_model()
                self.setup()
            try:
                super().optimise(print_output)
            except ValueError:
                # Reading the solution found a duty past a profile's end.
                if this_try is tries[-1] and limited is None:
                    raise
                continue
            if self.mSuccess == 1:
                if self.solver_run.termination_condition != "maxIterations":
                    return
                limited = limited or dict(vars(self))
        if limited is not None:
            vars(self).clear()
            vars(self).update(limited)

    def _further_tries(self) -> tuple[SolveTry, ...]:
        """The further tries that change this model: the wider limits and
        starts where a profile is segmented, more room for installed areas
        where the goal has them."""

        rated = self.minimisation_goal in ("rating", "retrofit")
        if self._segmented():
            return FURTHER_TRIES if rated else FURTHER_TRIES[:2]
        return FURTHER_TRIES[1:] if rated else ()

    def _segmented(self) -> bool:
        return any(
            profile.segmented
            for periods in (
                self.hot_profiles,
                self.cold_profiles,
                self.hot_utility_profiles,
                self.cold_utility_profiles,
            )
            for profiles in periods
            for profile in profiles
            if profile is not None
        )

    def get_post_process(self) -> None:
        post_process_fixed_structure(self)

    def output_to_cmd_line(self) -> None:
        return None

    # -- solver primitives (overridden in tests) --------------------------

    def _var(self, name: str, value: float, lb: float | None, ub: float | None):
        return self.m.Var(value=value, lb=lb, ub=ub)

    def _param(self, name: str, value: float):
        return self.m.Param(value=value)

    def _equal(self, lhs, rhs) -> None:
        self.m.Equation(lhs == rhs)

    def _at_least(self, lhs, rhs):
        return self.m.Equation(lhs >= rhs)

    def _minimise(self, expression) -> None:
        self.m.Minimize(expression)

    def _intermediate(self, expression, name: str):
        return self.m.Intermediate(expression)


__all__ = ["FixedStructureModel"]
