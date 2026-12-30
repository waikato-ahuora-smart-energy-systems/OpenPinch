"""StageWise heat-exchanger-network model coordinator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from ..solver.arrays import PreparedSolverArrays
from ._stagewise import equations as _equations
from ._stagewise import evolution as _evolution
from ._stagewise import free_streams as _free_streams
from ._stagewise import objectives as _objectives
from ._stagewise import postprocess as _postprocess
from ._stagewise import setup as _setup
from ._stagewise import site_utilities as _site
from ._stagewise import verification as _verification
from ._stagewise import warm_start as _warm_start
from ._stagewise.free_streams import FreeStream
from ._stagewise.heat_pump_block import HeatPumpBlock
from ._stagewise.level_targets import UtilityLevelTarget
from ._stagewise.site_utilities import SiteUtilities
from .base import BaseHeatExchangerNetworkModel


class StageWiseModel(BaseHeatExchangerNetworkModel):
    """Source-compatible StageWise model for private TDM/ESM construction."""

    def __init__(
        self,
        *,
        name: str,
        framework: Literal["TDM", "ESM", "PDM"],
        solver: Literal["couenne", "highs", "ipopt-pyomo"],
        solver_arrays: PreparedSolverArrays,
        stages: int,
        dTmin: float,
        z_restriction: list | None,
        min_dqda: float,
        minimisation_goal: Literal[
            "hot utility",
            "cold utility",
            "total utility",
            "utility costs",
            "heat recovery",
            "total cost",
            "variable total cost",
            "dQ/dA obj",
        ],
        non_isothermal_model: bool,
        integers: bool,
        tol: float,
        solver_options: Mapping[str, Any] | Sequence[str] | None = None,
        values_only: bool = False,
        staged_utilities: bool = False,
        level_targets: Sequence[UtilityLevelTarget] = (),
        stream_groups: tuple[Sequence[str], Sequence[str]] | None = None,
        site_utilities: SiteUtilities | None = None,
        free_streams: Mapping[str, FreeStream] | None = None,
        heat_pumps: Sequence[HeatPumpBlock] = (),
    ) -> None:
        self.stages = stages
        # Streams that move inside a box, by key (``_stagewise/free_streams.py``).
        self.free_streams = dict(free_streams or {})
        # Machines whose streams the model links and whose cost it carries
        # (``_stagewise/heat_pump_block.py``).
        self.heat_pumps = tuple(heat_pumps)
        # A site network's levels: the model closes each level per period
        # and costs the site's imports, letdowns and dumps instead of each
        # heater and cooler (``_stagewise/site_utilities.py``).
        self.site_utilities = site_utilities
        # Each level held at a duty over a group of streams, as a site
        # network holds each process's levels as ``HENS_SITE_LEVEL_HOLDS`` says
        # (``_stagewise/level_targets.py``).
        self.level_targets = tuple(level_targets)
        # A group label per hot and per cold stream: recovery matches only
        # streams of one group, as a site network matches within a process.
        self.stream_groups = (
            None
            if stream_groups is None
            else (tuple(stream_groups[0]), tuple(stream_groups[1]))
        )
        # Offer a heater and a cooler at every interior stage boundary, in
        # series between the stages (``_stagewise/staged_utilities.py``).
        self.staged_utilities = staged_utilities
        # A values-only model has the variables and parameters of a full one
        # but no constraints or objective: it holds copied values, such as an
        # amalgamated pinch design network, and is never solved.
        self.values_only = values_only
        super().__init__(
            name=name,
            framework=framework,
            solver=solver,
            solver_arrays=solver_arrays,
            dTmin=dTmin,
            z_restriction=z_restriction,
            min_dqda=min_dqda,
            minimisation_goal=minimisation_goal,
            non_isothermal_model=non_isothermal_model,
            integers=integers,
            tol=tol,
            solver_options=solver_options,
        )

    def setup(self) -> None:
        self.set_blank_input_parameters()
        self.get_model_parameters_from_solver_arrays()
        self.set_preprocessing()
        self.set_match_restrictions(self.z_restriction)
        self.set_stage_wise_superstructure()
        # The dQ/dA restriction is a constraint, which a values-only model
        # does not keep.
        if self.framework == "TDM" and not self.values_only:
            self.set_dqda_equations()
        self.set_obj()

    def set_preprocessing(self) -> None:
        """Pre-process SynHEAT superstructure parameters for all states."""

        return _setup.set_preprocessing(self)

    def set_stage_wise_superstructure(self) -> None:
        """Create StageWise variables, constraints, and binaries."""

        return _equations.set_stage_wise_superstructure(self)

    def _set_multiperiod_stage_wise_superstructure(self) -> None:
        """Create shared topology with state-indexed operating variables."""

        return _equations._set_multiperiod_stage_wise_superstructure(self)

    def set_dqda_equations(self) -> None:
        """Apply the source TDM minimum dQ/dA restriction."""

        return _equations.set_dqda_equations(self)

    def set_initial_values_for_variables(self, init_solution) -> None:
        """Warm-start this model from a solved parent model."""

        return _warm_start.set_initial_values_for_variables(self, init_solution)

    def get_net_benefit_evolution(
        self,
        print_output: bool,
        max_depth: int = 5,
        n_ad_branches: int = 1,
        n_rm_branches: int = 1,
        max_parallel: int = 1,
        no_improvement_patience: int | None = None,
        beam_width: int = 4,
        solved_topologies: dict | None = None,
        deadline: float | None = None,
    ):
        """Evolve topology using branched add/remove net-benefit heuristics."""

        return _evolution.get_net_benefit_evolution(
            self,
            print_output,
            max_depth,
            n_ad_branches,
            n_rm_branches,
            max_parallel,
            no_improvement_patience,
            beam_width=beam_width,
            solved_topologies=solved_topologies,
            deadline=deadline,
        )

    def get_n_minus_one_evolution(
        self,
        print_output: bool,
        unit: int,
        prev_case,
        *,
        solved: dict | None = None,
    ):
        """Build and solve the source minus-one topology evolution candidate."""

        return _evolution.get_n_minus_one_evolution(
            self, print_output, unit, prev_case, solved=solved
        )

    def get_n_plus_one_evolution(
        self,
        print_output: bool,
        unit: int,
        prev_case,
        *,
        solved: dict | None = None,
    ):
        """Build and solve the source plus-one topology evolution candidate."""

        return _evolution.get_n_plus_one_evolution(
            self, print_output, unit, prev_case, solved=solved
        )

    def _active_binary_value(self, value) -> float:
        """Delegate _active_binary_value to its owner helper."""

        return _evolution._active_binary_value(self, value)

    def set_obj(self) -> None:
        """Attach source StageWise objective expressions unchanged."""

        return _objectives.set_obj(self)

    def settle_solution(self) -> None:
        """Put each stream's stage boundaries where its duties leave it."""

        return _postprocess.settle_boundaries(self)

    def get_post_process(self) -> None:
        """Extract source post-process arrays after a successful solve."""

        return _postprocess.get_post_process(self)

    def _get_multiperiod_post_process(self) -> None:
        """Delegate _get_multiperiod_post_process to its owner helper."""

        return _postprocess._get_multiperiod_post_process(self)

    def get_lowest_benefit_HX(self) -> list[list[int]]:
        """Return the active exchanger with the lowest source net benefit."""

        return _postprocess.get_lowest_benefit_HX(self)

    def get_lowest_benefit_HX_candidates(self, limit: int) -> list[list[int]]:
        """Return active exchangers sorted by ascending source net benefit."""

        return _postprocess.get_lowest_benefit_HX_candidates(self, limit)

    def get_max_benefit_HX(self) -> list[list[int]]:
        """Return the inactive feasible exchanger with the highest alpha-dQ/dA."""

        return _postprocess.get_max_benefit_HX(self)

    def get_max_benefit_HX_candidates(self, limit: int) -> list[list[int]]:
        """Return inactive feasible exchangers sorted by descending alpha-dQ/dA."""

        return _postprocess.get_max_benefit_HX_candidates(self, limit)

    def _utilities_cost_value(
        self,
        side: str,
        period_index: int,
        duties_by_utility,
    ) -> float:
        "The solved site cost of a side when the model carries the balance."
        value = _site.site_cost_value(self, side, period_index)
        if value is not None:
            return value
        return super()._utilities_cost_value(side, period_index, duties_by_utility)

    def verify(self) -> tuple[bool, list[str]]:
        """Run the source solution checks used by topology evolution. A
        model with free streams is refused: the checks read each stream's
        given values (``_stagewise/free_streams.py``)."""

        _free_streams.refuse_verification(self)
        return _verification.verify(self)


__all__ = ["StageWiseModel"]
