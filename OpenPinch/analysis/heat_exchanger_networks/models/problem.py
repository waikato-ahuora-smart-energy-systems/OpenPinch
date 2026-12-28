"""Internal heat exchanger network problem shell behind the synthesis service."""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Any, Literal, Mapping, Sequence

from ....contracts.synthesis.result import HeatExchangerNetworkSynthesisResult
from ....contracts.synthesis.site import SiteUtilityLevels
from ....domain.enums import HeatExchangerNetworkDesignMethod
from ....domain.heat_exchanger_network import HeatExchangerNetwork
from ..extraction.service import (
    extract_heat_exchanger_network,
    extract_network_synthesis_result,
)
from ..site.sales import utility_loads, with_sale_limits
from ..solver import backend
from ..solver.arrays import (
    PreparedSolverArrays,
    sides_with_a_stream_out_of_reach,
)
from ..solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from ..solver.pinch_design_decomposition import PinchDesignDecomposition
from ..solver.utility_slices import (
    sliced_decomposition,
    utility_slices,
    with_utility_slices,
)
from ._base.interior_approach import replay_interior_cuts
from ._base.values import _assign_value, _set_value, _value
from ._pinch_design.equations import _unit_index_sets as _equations_unit_indices
from ._stagewise import staged_utilities as _staged
from ._stagewise.level_targets import site_level_targets
from ._stagewise.site_utilities import (
    SiteUtilities,
    priced_site_balance,
    with_site_cost,
)
from ._stagewise.warm_start import start_heat_positions
from .stage_packing import add_recovery_stage_packing_constraints
from .stagewise import StageWiseModel

FrameworkName = Literal["PDM", "TDM", "ESM"]

logger = logging.getLogger(__name__)

# More stages a pinch design side is tried at when its automatic count has
# no solution: a heat pump's evaporators below the pinch (or condensers
# above it) each add a pinch inside the side.
PDM_EXTRA_STAGES = 1


class ModelSliceUnavailableError(NotImplementedError):
    """Raised when a later migration slice is asked to run too early."""


@dataclass
class InternalHeatExchangerNetworkProblem:
    """OpenPinch-owned replacement for source ``HeatExchangerNetworkProblem``.

    This object is private solver state. HENS-07 constructs moved PDM and
    StageWise models from OpenPinch-prepared solver arrays and emits OpenPinch
    network/result data at the extraction boundary. HENS-08 still owns
    stage reduction and topology evolution.
    """

    solver_arrays: PreparedSolverArrays
    name: str = ""
    framework: FrameworkName = "TDM"
    solver: str = "couenne"
    dTmin: float = 0.1
    # The synthesis task's dt_cont multiplier, recorded on extracted networks.
    dt_cont_multiplier: float | None = None
    # The share of each match's pinch design approach a thermal derivative or
    # evolution task holds (``HENS_MIN_EXCHANGER_APPROACH_SHARE``), recorded
    # on extracted networks so a later fit or rating holds the same.
    approach_share: float | None = None
    min_dqda: float = 0.0
    z_restriction: list | None = None
    minimisation_goal: str = "hot utility"
    non_isothermal_model: bool = False
    integers: bool = True
    parent: "InternalHeatExchangerNetworkProblem | None" = None
    tol: float = 1e-3
    solver_options: Mapping[str, Any] | Sequence[str] | None = None
    stage_selection: str | list[str] = "automated"
    stages: int | None = None
    synthesis_task_id: str | None = None
    pinch_decompositions: Mapping[str, PinchDesignDecomposition] | None = None
    # PDM only: how many extra networks to collect at the fewest units and at
    # one more unit. Each becomes a problem in ``pdm_variants``.
    pdm_network_limits: tuple[int, int] = (0, 0)
    pdm_variants: list["InternalHeatExchangerNetworkProblem"] = field(
        default_factory=list, init=False
    )
    # PDM only: above 0, the heuristic pinch design method builds up to this
    # many networks instead of the MILP sides; extra ones go in
    # ``pdm_variants``.
    heuristic_network_limit: int = 0
    heuristic_report: dict[str, Any] = field(default_factory=dict, init=False)
    # Staged heaters and coolers, utilities in series between the stages
    # (``_stagewise/staged_utilities.py``). A stage-wise task also takes them
    # on when its parent's network has them.
    staged_utilities: bool = False
    # PDM with staged utilities: the sides of the pinch that take them.
    staged_sides: frozenset[str] = field(
        default=frozenset({"above", "below"}), init=False
    )
    # PDM with staged utilities: each side holds each utility level at its
    # target (placement by temperature). Off, the sides' utility cost decides
    # each staged duty (placement by price).
    hold_utility_levels: bool = False
    # With levels held, slice sliding utilities into slices in series
    # (``../solver/utility_slices.py``); off, each heater or cooler runs its
    # utility over the whole range.
    utility_slicing: bool = True
    # Each utility's targeted duty per period (kW), when a pinch design holds
    # the levels; tasks built on it inherit them, and extracted networks
    # carry them so ranking can put level-held networks first.
    utility_level_targets: dict[str, list[float]] | None = field(
        default=None, init=False
    )
    # A site design: each process's targeted duty per period by utility
    # name, keyed by its stream-key prefix. The stage-wise model holds each
    # process's levels and matches streams only within a process
    # (``_stagewise/level_targets.py:site_level_targets``).
    site_processes: Mapping[str, Mapping[str, Sequence[float]]] | None = None
    # How a site design holds each process's levels: "fixed" at its targets,
    # "at_least" at or above them, "relaxed" not at all (the site utility
    # balance prices them) (``HENS_SITE_LEVEL_HOLDS``).
    site_level_holds: str = "fixed"
    # Whether a single process's stage-wise model keeps the levels its pinch
    # design held (``utility_level_targets``): "none", or "fixed" at the
    # targets (``HENS_EVOLUTION_LEVEL_HOLDS``). A site task holds by process
    # instead.
    level_holds: str = "none"
    # The levels to hold when ``level_holds`` is "fixed": those the network
    # this task starts from holds (``reporting.ranking.held_utility_levels``).
    # A design that dropped the levels on one side of the pinch still
    # records every target; holding it to those it missed could fail or
    # move the split it chose. ``None`` holds ``utility_level_targets``.
    held_level_targets: dict[str, list[float]] | None = None
    # A site task's utility levels (``../site/levels.py``): its stage-wise
    # model carries the site utility balance, so the site pays only for
    # its net utility use (``_stagewise/site_utilities.py``).
    site_utility_system: Any = None

    def load_model(
        self,
        *,
        model_factories: Mapping[str, Any] | None = None,
    ) -> None:
        """Construct the private PDM or StageWise model for this task."""

        self._model_factories = model_factories
        self._record_level_targets()
        self._slice_utilities()
        self.args = {
            "name": self.name,
            "framework": self.framework,
            "solver": self.solver,
            "solver_arrays": self.solver_arrays,
            "dTmin": self.dTmin,
            "min_dqda": self.min_dqda,
            "z_restriction": self.z_restriction,
            "minimisation_goal": self.minimisation_goal,
            "non_isothermal_model": self.non_isothermal_model,
            "integers": self.integers,
            "tol": self.tol,
            "solver_options": self.solver_options,
        }
        if self.framework == "TDM":
            self.args["solver_options"] = _with_time_limit(
                self.solver, self.solver_options, seconds=backend.TDM_TIME_LIMIT
            )
        elif self.framework == "ESM":
            self.args["solver_options"] = _with_time_limit(
                self.solver, self.solver_options, seconds=backend.EVOLUTION_TIME_LIMIT
            )
        if self.staged_utilities or getattr(
            getattr(self.parent, "case", None), "staged_utilities", False
        ):
            self.args["staged_utilities"] = True
        if self.hold_utility_levels and self.framework == "PDM":
            self.args["hold_utility_levels"] = True
        if self.site_processes is not None and self.framework != "PDM":
            targets, groups = site_level_targets(
                self.solver_arrays,
                self.site_processes,
                at_least=self.site_level_holds == "at_least",
            )
            # "relaxed" holds no level: the site utility balance prices what
            # each process takes, and its streams still match within it.
            self.args["level_targets"] = (
                () if self.site_level_holds == "relaxed" else targets
            )
            self.args["stream_groups"] = groups
        elif (
            self.level_holds != "none"
            and self.framework != "PDM"
            and self.utility_level_targets
        ):
            # One process: its design's levels, held over all its streams
            # (the group "" takes every stream; no match is ruled out).
            held = (
                self.utility_level_targets
                if self.held_level_targets is None
                else self.held_level_targets
            )
            targets, _groups = site_level_targets(self.solver_arrays, {"": held})
            self.args["level_targets"] = targets
        if self.site_utility_system is not None and self.framework != "PDM":
            self.args["site_utilities"] = SiteUtilities(
                self.site_utility_system.levels,
                *self.site_utility_system.members(self.solver_arrays),
            )
        if self.framework == "PDM":
            self._build_pdm(model_factories=model_factories)
            return
        self._build_stage_wise(model_factories=model_factories)

    def _record_level_targets(self) -> None:
        """Keep the levels a design holds, or its parent's, by utility name."""

        if self.utility_level_targets is not None:
            return
        parent_targets = getattr(self.parent, "utility_level_targets", None)
        if parent_targets is not None:
            self.utility_level_targets = parent_targets
            return
        if self.site_processes is not None:
            totals: dict[str, list[float]] = {}
            for levels in self.site_processes.values():
                for name, duties in levels.items():
                    duties = [float(duty) for duty in duties]
                    totals[name] = (
                        [a + b for a, b in zip(totals[name], duties)]
                        if name in totals
                        else duties
                    )
            self.utility_level_targets = totals
            return
        if not (
            self.framework == "PDM"
            and self.hold_utility_levels
            and self.pinch_decompositions
        ):
            return
        decomposition = self.pinch_decompositions["above"]
        slices = {
            label: parent
            for side in utility_slices(self.solver_arrays).values()
            for label, (parent, _share) in side.items()
        }
        targets: dict[str, list[float]] = {}
        for names, field_name in (
            (decomposition.hot_utility_identities, "hot_utility_level_targets"),
            (decomposition.cold_utility_identities, "cold_utility_level_targets"),
        ):
            for u, name in enumerate(names):
                name = slices.get(name, name)
                duties = [
                    float(getattr(target, field_name)[u])
                    for target in decomposition.period_targets
                ]
                if name in targets:
                    duties = [a + b for a, b in zip(targets[name], duties)]
                targets[name] = duties
        self.utility_level_targets = targets

    def _slice_utilities(self) -> None:
        """Slice sliding utilities where the levels are held, or as the parent.

        A pinch design that holds its levels runs each sliding utility
        through slices in series (``../solver/utility_slices.py``), each
        slice taking its share of the level's target; a task built on a
        sliced parent takes the parent's slices, so its warm start and staged
        units line up. Heater and cooler restrictions are copied to each
        slice of their utility.
        """

        if utility_slices(self.solver_arrays):
            return
        parent_arrays = getattr(self.parent, "solver_arrays", None)
        if parent_arrays is not None and utility_slices(parent_arrays):
            sliced = with_utility_slices(self.solver_arrays, like=parent_arrays)
        elif (
            (self.framework == "PDM" or self.site_processes is not None)
            # Utilities in series, held at their targets or priced (finding
            # 13 of the 2026-12-16 review): a sliding utility serves two
            # streams in series only through its slices.
            and (self.hold_utility_levels or self.staged_utilities)
            and self.utility_slicing
        ):
            sliced = with_utility_slices(self.solver_arrays)
        else:
            return
        if sliced is self.solver_arrays:
            return
        before = self.solver_arrays
        self.solver_arrays = sliced
        if self.pinch_decompositions is not None:
            self.pinch_decompositions = {
                name: sliced_decomposition(decomposition, sliced)
                for name, decomposition in self.pinch_decompositions.items()
            }
        if self.z_restriction is not None:
            self.z_restriction = _sliced_restriction(self.z_restriction, before, sliced)

    def get_solution(
        self,
        *,
        print_output: bool = True,
        evolution: bool | None = None,
        evolution_n_ad_branches: int = 1,
        evolution_n_rm_branches: int = 1,
        evolution_max_parallel: int = 1,
        evolution_no_improvement_patience: int | None = None,
        evolution_beam_width: int = 4,
        evolution_solved_topologies: dict | None = None,
        evolution_deadline: float | None = None,
        model_factories: Mapping[str, Any] | None = None,
    ) -> Any:
        """Load, solve, and return the private solved model for this task."""

        unreduced_case = None
        try:
            self.load_model(model_factories=model_factories)
            if self.framework == "PDM":
                self._solve_pinch_design(
                    print_output=print_output, model_factories=model_factories
                )
            else:
                self.case.optimise(print_output=print_output)
                if self.framework == "ESM" and self.case.mSuccess != 1:
                    self._try_first_solve_again(
                        print_output=print_output, model_factories=model_factories
                    )
            # Heuristic networks are already reduced to their non-empty
            # stages; reducing by share of recovery would trade it for utility.
            if self.framework in {"PDM", "TDM"} and self.heuristic_network_limit <= 0:
                unreduced_case = self.case
                self.case = self.remove_unused_stages(self.case)
            if (
                self.framework == "PDM"
                and self.heuristic_network_limit <= 0
                and self.case.mSuccess == 1
            ):
                self.pdm_variants = self._collect_pdm_variants(model_factories)
            if evolution:
                evolved = self.case.get_net_benefit_evolution(
                    print_output=print_output,
                    n_ad_branches=evolution_n_ad_branches,
                    n_rm_branches=evolution_n_rm_branches,
                    max_parallel=evolution_max_parallel,
                    no_improvement_patience=evolution_no_improvement_patience,
                    beam_width=evolution_beam_width,
                    solved_topologies=evolution_solved_topologies,
                    deadline=evolution_deadline,
                )
                if evolved is not None:
                    self.case = evolved
            return self.case
        except ValueError as exc:
            self.solution_failure_reason = str(exc)
            return None
        finally:
            # Results live on the model variables now; drop every run
            # directory this solve created, including unsolved PDM sides and
            # the never-solved amalgamated network.
            for model in (
                getattr(self, "above", None),
                getattr(self, "below", None),
                unreduced_case,
                getattr(self, "case", None),
            ):
                _cleanup_model(model)

    def _solve_pinch_design(
        self, *, print_output: bool, model_factories: Mapping[str, Any] | None
    ) -> None:
        """Solve a pinch design and, where a stream's utility cannot finish it,
        once more with units between the stages of that side.

        A side of one utility offers a stream one unit on it, at its end. A
        stream whose target the utility cannot reach at the task's approach
        needs its unit before its last match instead, which the pinch rules
        give up on; no other design changes.
        """

        def solve() -> None:
            if self.heuristic_network_limit > 0:
                self._solve_heuristic_pdm()
            else:
                self._solve_pdm(print_output=print_output)

        try:
            solve()
        except ValueError:
            sides = sides_with_a_stream_out_of_reach(self.solver_arrays)
            if self.staged_utilities or not sides:
                raise
            for side in (self.above, self.below):
                _cleanup_model(side)
            self.staged_utilities = True
            self.staged_sides = sides
            self.load_model(model_factories=model_factories)
            solve()

    def _try_first_solve_again(
        self, *, print_output: bool, model_factories: Mapping[str, Any] | None
    ) -> None:
        """Solve an evolution's failed starting network from Ipopt's other starts.

        Each further try is a new model from the same starting values, with
        the next of ``backend.IPOPT_RETRIES`` under the task's own options.
        With a stream in segments one try under the task's own options comes
        first, and every try starts the stream's heats where the seed's
        duties have them (``start_heat_positions``). The solves after it keep
        the task's own options alone.
        """

        own_options = self.args["solver_options"] or {}
        if self.solver != "ipopt-pyomo":
            return
        tries = () if "mu_init" in own_options else backend.IPOPT_RETRIES
        segmented = bool(getattr(self.case, "_piecewise_active_mappings", None))
        if segmented:
            tries = ({}, *tries)
        for options in tries:
            self.args["solver_options"] = {**options, **own_options}
            self._build_stage_wise(model_factories=model_factories)
            if segmented:
                start_heat_positions(self.case)
            self.case.optimise(print_output=print_output)
            if self.case.mSuccess == 1:
                break
        self.args["solver_options"] = own_options
        self.case.solver_options = own_options

    def extract_network(self, *, run_id: str) -> HeatExchangerNetwork:
        """Convert the solved private case into an OpenPinch network result."""

        return self.extract_candidate_network(self.case, run_id=run_id)

    def extract_candidate_network(
        self, candidate: Any, *, run_id: str
    ) -> HeatExchangerNetwork:
        """Convert one solved model of this task, such as a search candidate."""

        network = extract_heat_exchanger_network(
            candidate,
            self.solver_arrays,
            run_id=run_id,
            task_id=self.synthesis_task_id,
            method=self._result_method(),
            dt_cont_multiplier=self.dt_cont_multiplier,
            stage_count=getattr(
                candidate, "stages", getattr(candidate, "S", self.stages)
            ),
        )
        balance = priced_site_balance(candidate, self._levels_with_sale_limits(network))
        if balance is not None:
            network = with_site_cost(network, balance)
        if self.approach_share is not None:
            # Also in the summary metrics, which a network's JSON keeps.
            share = {"min_exchanger_approach_share": float(self.approach_share)}
            network = network.model_copy(
                update={
                    "source_metadata": network.source_metadata | share,
                    "summary_metrics": network.summary_metrics | share,
                }
            )
        if self.utility_level_targets is None:
            return network
        return network.model_copy(
            update={
                "source_metadata": network.source_metadata
                | {"utility_level_targets": self.utility_level_targets}
            }
        )

    def _levels_with_sale_limits(self, network) -> SiteUtilityLevels | None:
        """The site's levels, each outlet that pays limited to the heat
        ``network`` has left over; ``None`` without a site balance."""

        if self.site_utility_system is None:
            return None
        return with_sale_limits(
            self.site_utility_system,
            utility_loads(network),
            self.solver_arrays,
            self.site_processes or (),
        ).levels

    def extract_result(
        self,
        *,
        run_id: str,
        problem_id: str | None = None,
        workspace_variant: str | None = None,
        period_id: str | None = None,
    ) -> HeatExchangerNetworkSynthesisResult:
        """Return the serializable result data for the service boundary."""

        return extract_network_synthesis_result(
            self.case,
            self.solver_arrays,
            run_id=run_id,
            task_id=self.synthesis_task_id,
            problem_id=problem_id,
            workspace_variant=workspace_variant,
            period_id=period_id,
            solver_name=self.solver,
            method=self._result_method(),
            stage_count=getattr(self.case, "S", self.stages),
        )

    def _result_method(self) -> str:
        """The method extracted networks are labelled with."""

        if self.framework == "PDM" and self.heuristic_network_limit > 0:
            return HeatExchangerNetworkDesignMethod.HeuristicPinchDesign.value
        return self.framework

    def _build_pdm(
        self,
        *,
        model_factories: Mapping[str, Any] | None,
    ) -> None:
        """Construct source PDM above/below models with private decompositions."""

        decompositions = dict(self.pinch_decompositions or {})
        if "above" not in decompositions or "below" not in decompositions:
            raise ValueError(
                "PDM construction requires above and below pinch decomposition "
                "records from the OpenPinch targeting boundary."
            )
        factory = self._model_factory(
            model_factories,
            "pinch_design_method",
            default="PinchDecompModel",
        )
        solver_options = _with_time_limit(
            self.solver,
            self.args.get("solver_options"),
            seconds=backend.PDM_TIME_LIMIT,
        )
        self.above = factory(
            **(
                self._side_args("above")
                | {
                    "solver_options": solver_options,
                    "name": f"above pinch {self.dTmin}",
                    "pinch_loc": "above",
                    "minimisation_goal": "hot utility",
                    "pinch_decomposition": decompositions["above"],
                    "stage_selection": self.stage_selection,
                }
            )
        )
        self.below = factory(
            **(
                self._side_args("below")
                | {
                    "solver_options": solver_options,
                    "name": f"below pinch {self.dTmin}",
                    "pinch_loc": "below",
                    "minimisation_goal": "cold utility",
                    "pinch_decomposition": decompositions["below"],
                    "stage_selection": self.stage_selection,
                }
            )
        )

    def _build_stage_wise(
        self,
        *,
        model_factories: Mapping[str, Any] | None,
    ) -> None:
        """Construct a TDM/ESM model from explicit or parent stage state."""

        stages = self.stages
        if stages is None and self.parent is not None:
            stages = getattr(
                self.parent.case,
                "stages",
                getattr(self.parent.case, "S", None),
            )
        if stages is None:
            raise ValueError(
                "Stage-wise models require an explicit stage count or a parent "
                "solution."
            )
        factory = self._model_factory(
            model_factories,
            "stagewise",
            default="StageWiseModel",
        )
        self.case = factory(**self.args, stages=stages)
        if self.parent is not None:
            self.case.set_initial_values_for_variables(self.parent.case)
        elif self.staged_utilities and not self.integers:
            placed = self._placed_staged_units(stages)
            if placed is None and self.site_processes is None:
                # Every unit offered would run: better none between stages.
                self.args.pop("staged_utilities", None)
                self.case = factory(**self.args, stages=stages)
            if placed is not None:
                self.case.set_initial_values_for_variables(placed)
                # The seed sets the matches: one the MILP left without duty
                # reads as off after its post-processing, but stays in use.
                for i, j, k in product(
                    range(self.case.I), range(self.case.J), range(self.case.S)
                ):
                    if self.case.z_allowed[i][j][k] > 0:
                        _assign_value(self.case.z[i][j][k], 1)

    def _placed_staged_units(self, stages: int):
        """Place a seeded task's staged units before it is relaxed.

        A relaxed model holds each staged unit at its warm-start flag, and
        a seed has no parent to take them from (every unit would run). A
        MILP on the seed's recovery topology, isothermal and priced by
        utility cost, with every seed match kept in use, holds the levels
        and picks the units; it is linear,
        so HiGHS solves it, within ``backend.PLACED_UNITS_TIME_LIMIT`` or
        the time limit in the task's own solver options: a solve stopped
        there gives its incumbent. Without HiGHS, or when it fails, a site
        task runs as built and another without units between its stages.
        """

        try:
            backend.require_solver_backend("highs")
        except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
            return None
        placed = StageWiseModel(
            **(
                self.args
                | {
                    "name": f"placed-{self.name}",
                    "solver": "highs",
                    "solver_options": _with_time_limit(
                        "highs",
                        None,
                        seconds=(
                            _ipopt_time_limit(
                                backend._normalise_solver_options(
                                    self.args.get("solver_options")
                                )
                            )
                            or {}
                        ).get("max_wall_time", backend.PLACED_UNITS_TIME_LIMIT),
                    ),
                    "minimisation_goal": "utility costs",
                    "non_isothermal_model": False,
                    "integers": True,
                    "tol": 1e-6,
                }
            ),
            stages=stages,
        )
        # The seed's matches stay: the MILP picks the staged units only.
        for i, j, k in product(range(placed.I), range(placed.J), range(placed.S)):
            if placed.z_allowed[i][j][k] > 0:
                placed.m.Equation(placed.z[i][j][k] == 1)
        placed.optimise(False)
        return placed if placed.mSuccess == 1 else None

    def _solve_pdm(self, *, print_output: bool = True) -> None:
        """Solve PDM sides and amalgamate them before stage reduction."""

        if self.above.side_required:
            self.above.optimise(print_output=print_output)
            self.above = self._side_without_levels_if_failed("above", self.above)
            self.above = self._side_with_more_stages_if_failed("above", self.above)
            self.above = self._fewest_units_side("above", self.above)
        if self.below.side_required:
            self.below.optimise(print_output=print_output)
            self.below = self._side_without_levels_if_failed("below", self.below)
            self.below = self._side_with_more_stages_if_failed("below", self.below)
            self.below = self._fewest_units_side("below", self.below)
        self.case = self.above.amalgamate_networks(
            below_case=self.below,
            above_case=self.above,
        )
        self._carry_unconverged_side_solve()
        self.case.get_post_process()
        if print_output:
            self.case.output_to_cmd_line()
        self.args.update(
            {
                "name": f"PDM amalgamated {self.dTmin}",
                "minimisation_goal": "total utility",
                "tol": self.tol,
            }
        )

    def _side_args(self, name: str) -> dict[str, Any]:
        """Model arguments for a side, without staging if it fell back."""
        args = dict(self.args)
        if name in getattr(self, "_sides_without_levels", ()):
            args.pop("staged_utilities", None)
            args.pop("hold_utility_levels", None)
        if name not in self.staged_sides:
            args.pop("staged_utilities", None)
        return args

    def _drop_levels(self, name: str) -> None:
        self._sides_without_levels = {
            *getattr(self, "_sides_without_levels", ()),
            name,
        }

    def _side_without_levels_if_failed(self, name: str, side):
        """Re-solve a side that cannot hold its utility levels without them.

        Targeting splits utility between levels over the composite curves;
        one exchanger may not be able to use a level there (a utility with a
        fixed outlet, such as hot water, facing a stream that enters above
        it). The side is then solved as before staging, with levels chosen
        by price, and later sides for it (fewest units, variants) follow.
        """

        if side.mSuccess == 1 or not getattr(side, "hold_utility_levels", False):
            return side
        logger.warning(
            "[%s] The %s pinch side cannot hold its utility levels at their "
            "targets; it is solved without them, choosing levels by price.",
            self.name,
            name,
        )
        self._drop_levels(name)
        factory = self._model_factory(
            getattr(self, "_model_factories", None),
            "pinch_design_method",
            default="PinchDecompModel",
        )
        retry = factory(
            **(
                self._side_args(name)
                | {
                    "name": f"{side.name} without levels",
                    "pinch_loc": name,
                    "minimisation_goal": side.minimisation_goal,
                    "pinch_decomposition": self.pinch_decompositions[name],
                    "stage_selection": self.stage_selection,
                    "solver_options": side.solver_options,
                }
            )
        )
        retry.optimise(print_output=False)
        _cleanup_model(side)
        return retry

    def _side_with_more_stages_if_failed(self, name: str, side):
        """Re-solve a side that failed at its automatic stage count with
        up to ``PDM_EXTRA_STAGES`` more stages.

        The automatic count is the side's larger number of active hot or
        cold streams. A side with pinches of its own inside it, such as a
        heat pump's evaporators set against the grand composite curve, can
        need more. The first count that solves is kept in the side's
        decomposition, so later solves of the side (fewest units, variants)
        use it. A side whose count was set (``HENS_PDM_STAGES``) is left as
        it failed.
        """

        decomposition = side.pinch_decomposition
        if side.mSuccess == 1 or decomposition.manual_stage_selection is not None:
            return side
        factory = self._model_factory(
            getattr(self, "_model_factories", None),
            "pinch_design_method",
            default="PinchDecompModel",
        )
        for stages in range(side.S + 1, side.S + PDM_EXTRA_STAGES + 1):
            wider = decomposition.model_copy(
                update={
                    "S": stages,
                    "K": stages + 1,
                    "manual_stage_selection": (stages, stages),
                }
            )
            retry = factory(
                **(
                    self._side_args(name)
                    | {
                        "name": f"{side.name} {stages} stages",
                        "pinch_loc": name,
                        "minimisation_goal": side.minimisation_goal,
                        "pinch_decomposition": wider,
                        "stage_selection": [stages, stages],
                        "solver_options": side.solver_options,
                    }
                )
            )
            retry.optimise(print_output=False)
            if retry.mSuccess == 1:
                logger.warning(
                    "[%s] The %s pinch side has no solution at %d stages; it "
                    "is solved at %d.",
                    self.name,
                    name,
                    side.S,
                    stages,
                )
                self.pinch_decompositions = {
                    **self.pinch_decompositions,
                    name: wider,
                }
                _cleanup_model(side)
                return retry
            _cleanup_model(retry)
        return side

    def _fewest_units_side(self, name: str, side):
        """Re-solve a side for the fewest units among the matches it used.

        Minimum utility cost leaves the binaries free once the targets are
        met, so an integer solver may keep matches the network does not need
        (thousands of sub-kilowatt matches on a 64-stream case). The side's
        energy balance holds its utility at the target, and its own solution
        is feasible on its own matches, so the re-solve keeps the utility and
        can only drop units. The original side is kept if it fails.
        """

        if side.mSuccess != 1 or self.solver not in backend.INTEGER_SOLVERS:
            return side
        factory = self._model_factory(
            getattr(self, "_model_factories", None),
            "pinch_design_method",
            default="PinchDecompModel",
        )
        sparse = factory(
            **(
                self._side_args(name)
                | {
                    "name": f"{name} pinch {self.dTmin} fewest units",
                    "pinch_loc": name,
                    "minimisation_goal": "min units",
                    "utility_cost_cap": _minimum_utility_cost(side),
                    "solver_options": _with_time_limit(
                        self.solver, self.args.get("solver_options")
                    ),
                    # Its own stages, which may be more than its proposals'.
                    "pinch_decomposition": side.pinch_decomposition,
                    "stage_selection": side.stage_selection,
                }
            )
        )
        _start_from_side(sparse, side)
        sparse.optimise(print_output=False)
        if not _replaces(sparse, side):
            _cleanup_model(sparse)
            return side
        # Stopping at the time limit leaves a network at the same, proven,
        # minimum utility: the side keeps the first solve's convergence.
        sparse.solver_run = replace(
            sparse.solver_run,
            termination_condition=side.solver_run.termination_condition,
        )
        # The swapped side's objective is its unit count; keep the utility
        # cost the variants are capped at.
        sparse.minimum_utility_cost = _minimum_utility_cost(side)
        _cleanup_model(side)
        return sparse

    def _collect_pdm_variants(
        self, model_factories: Mapping[str, Any] | None
    ) -> list["InternalHeatExchangerNetworkProblem"]:
        """The extra networks, or none if collecting them fails.

        The main network is solved by then, so a failure here only loses the
        extra networks.
        """

        try:
            return self._solve_pdm_variants(model_factories)
        except (
            ValueError,
            MissingSynthesisDependencyError,
            MissingSynthesisSolverError,
        ) as exc:
            logger.warning("[%s] extra PDM networks not collected: %s", self.name, exc)
            return []

    def _solve_pdm_variants(
        self, model_factories: Mapping[str, Any] | None
    ) -> list["InternalHeatExchangerNetworkProblem"]:
        """Collect extra networks from minimum-unit side topologies.

        Each required side is re-solved for the fewest units, with no-good
        cuts excluding its minimum-utility topology and every one found: up to
        the first limit with its fewest units, then, at least one unit more
        required, up to the second with one unit more. Side pairs with the
        fewest total units, then one more, become variants up to
        ``pdm_network_limits``. Needs a solver that keeps integers.
        """

        at_minimum, one_more = self.pdm_network_limits
        if at_minimum + one_more <= 0 or self.solver not in backend.INTEGER_SOLVERS:
            return []
        if not all(
            side.solver_run.converged
            for side in (self.above, self.below)
            if side.side_required
        ):
            # A side stopped at its limit has an unproven minimum utility, so
            # the extra networks would have no sound cost cap.
            return []
        sides = {
            name: self._minimum_unit_sides(
                name, side, (at_minimum, one_more), model_factories
            )
            for name, side in (("above", self.above), ("below", self.below))
        }
        pairs = sorted(
            (
                (_side_units(above) + _side_units(below), index_a + index_b, a, b)
                for index_a, (a, above) in enumerate(enumerate(sides["above"]))
                for index_b, (b, below) in enumerate(enumerate(sides["below"]))
                if (a, b) != (0, 0)
            ),
            key=lambda pair: pair[:2] + (pair[2], pair[3]),
        )
        fewest = min(
            min(_side_units(side) for side in sides["above"])
            + min(_side_units(side) for side in sides["below"]),
            pairs[0][0] if pairs else 0,
        )
        from ..reporting.ranking import network_structure_signature

        seen = {
            network_structure_signature(self.extract_network(run_id="pdm-variants"))
        }
        variants = []
        # Each quota is filled with distinct networks: a pair that repeats a
        # network already kept does not use up a place.
        for units, quota in ((fewest, at_minimum), (fewest + 1, one_more)):
            kept = 0
            for _units, _rank, a, b in (pair for pair in pairs if pair[0] == units):
                if kept >= quota:
                    break
                variant = self._pdm_variant(sides["above"][a], sides["below"][b])
                if variant is None:
                    continue
                signature = network_structure_signature(
                    variant.extract_network(run_id="pdm-variants")
                )
                if signature not in seen:
                    seen.add(signature)
                    variants.append(variant)
                    kept += 1
        # Results live on the model variables: drop the found sides' run
        # directories (get_solution drops the primary sides').
        for found in sides.values():
            for side in found[1:]:
                _cleanup_model(side)
        return variants

    def _minimum_unit_sides(
        self,
        name: str,
        primary,
        quotas: tuple[int, int],
        model_factories: Mapping[str, Any] | None,
    ) -> list:
        """The primary side, then its minimum-unit and one-more-unit sides.

        Up to ``quotas[0]`` sides with the fewest units (the primary's, or
        fewer if a side found has fewer; at least one when a one-more side
        is wanted, to count from), then, with at least one unit more
        required, up to ``quotas[1]`` with one unit more. Only a sound solve
        counts (``_sound_side``).
        """

        if not primary.side_required or primary.mSuccess != 1:
            return [primary]
        at_minimum, one_more = quotas
        factory = self._model_factory(
            model_factories,
            "pinch_design_method",
            default="PinchDecompModel",
        )
        excluded = [primary.used_units()]
        fewest = primary.n_units
        found = []

        def solve(floor: int | None):
            side = factory(
                **(
                    self._side_args(name)
                    | {
                        "name": f"{name} pinch {self.dTmin} min units {len(found)}",
                        "pinch_loc": name,
                        "minimisation_goal": "min units",
                        "utility_cost_cap": _minimum_utility_cost(primary),
                        "solver_options": _with_time_limit(
                            self.solver, self.args.get("solver_options")
                        ),
                        "pinch_decomposition": self.pinch_decompositions[name],
                        "stage_selection": self.stage_selection,
                    }
                )
            )
            if not hasattr(side, "recovery_stage_active"):
                # Without packing, topologies that differ only in which
                # stages are empty amalgamate into the same network.
                add_recovery_stage_packing_constraints(side)
            for pattern in excluded:
                side.exclude_units(pattern)
            if floor is not None:
                side.require_units(floor)
            # The search ends with a solve its cuts leave infeasible.
            side.failure_log_level = logging.DEBUG
            side.optimise(print_output=False)
            if not _sound_side(side, primary) or side.used_units() in excluded:
                _cleanup_model(side)
                return None
            excluded.append(side.used_units())
            return side

        # Minimum tier. The cut-only search finds the fewest units first; the
        # primary was minimised only within its own matches, so a side with
        # fewer units than it resets the minimum. The one-more tier counts
        # from that minimum, so it needs one such side even when none is
        # asked for; pair selection then keeps it out of the variants.
        carried = None
        kept = 0
        while kept < max(at_minimum, min(one_more, 1)):
            side = solve(None)
            if side is None:
                break
            if side.n_units > fewest:
                carried = side
                break
            fewest = side.n_units
            found.append(side)
            kept += 1
        # One-more tier, at least one unit over the minimum.
        kept = 0
        if carried is not None:
            if carried.n_units == fewest + 1 and one_more > 0:
                found.append(carried)
                kept = 1
            else:
                _cleanup_model(carried)
        while kept < one_more:
            side = solve(fewest + 1)
            if side is None:
                break
            if side.n_units != fewest + 1:
                _cleanup_model(side)
                break
            found.append(side)
            kept += 1
        return [primary, *found]

    def _solve_heuristic_pdm(self) -> None:
        """Realise heuristic pinch design proposals as networks.

        Each required side's proposals are solved for minimum utility with
        only their matches, heaters and coolers allowed; a side that fails is
        dropped. Side pairs, fewest proposal ranks first, are amalgamated,
        stage-reduced and verified like the extra PDM networks, and repeats
        are dropped, up to ``heuristic_network_limit`` networks. The first
        becomes this problem's case, the others ``pdm_variants``.

        Past ``backend.HEURISTIC_STAGE_TIME_LIMIT`` seconds of wall clock, a
        side stops at its first realised proposal (holding its utility
        levels, it tries one more proposal and then drops them) and the
        pairing at its first network; the networks found so far are kept,
        with a warning.
        """

        from ..heuristic.enumeration import propose_side_topologies
        from ..heuristic.side_streams import pinch_side
        from ..reporting.ranking import network_structure_signature

        limit = self.heuristic_network_limit
        deadline = time.monotonic() + backend.HEURISTIC_STAGE_TIME_LIMIT
        report: dict[str, Any] = {
            "proposed": {},
            "realised": {},
            "repeated_sides": {"above": 0, "below": 0},
            "time_limited": False,
        }
        sides = {}
        # Repeats of each realised side, by identity: stand-ins for a
        # pairing of that side that fails.
        alternates: dict[int, list] = {}
        for name in ("above", "below"):
            template = getattr(self, name)
            if not template.side_required:
                sides[name] = [template]
                continue
            proposals = propose_side_topologies(pinch_side(template), limit=limit)
            realised = self._realise_proposals(
                name, proposals, alternates, report, deadline
            )
            if not realised and self._side_args(name).get("hold_utility_levels"):
                logger.warning(
                    "[%s] No %s pinch side proposal holds the utility levels "
                    "at their targets; they are realised without them, "
                    "choosing levels by price.",
                    self.name,
                    name,
                )
                self._drop_levels(name)
                realised = self._realise_proposals(
                    name, proposals, alternates, report, deadline
                )
            report["proposed"][name] = len(proposals)
            report["realised"][name] = len(realised)
            sides[name] = self._cheapest_utility_sides(name, template, realised)
        pairs = sorted(
            product(enumerate(sides["above"]), enumerate(sides["below"])),
            key=lambda pair: (pair[0][0] + pair[1][0], pair[0][0]),
        )
        networks: list[InternalHeatExchangerNetworkProblem] = []
        seen: set = set()
        failed = repeated = 0
        for (_a, above), (_b, below) in pairs:
            if len(networks) >= limit:
                break
            if networks and time.monotonic() >= deadline:
                report["time_limited"] = True
                break
            variant = self._verified_heuristic_variant(above, below, alternates)
            if variant is None:
                failed += 1
                continue
            signature = network_structure_signature(
                variant.extract_network(run_id="heuristic-pdm")
            )
            if signature in seen:
                repeated += 1
                continue
            seen.add(signature)
            networks.append(variant)
        # Results live on the model variables: drop every side's run directory,
        # and the unsolved templates' that the realised sides replace.
        repeats = [side for group in alternates.values() for side in group]
        for side in (
            sides["above"] + sides["below"] + repeats + [self.above, self.below]
        ):
            _cleanup_model(side)
        report.update(
            pairs=len(pairs), failed=failed, repeated=repeated, networks=len(networks)
        )
        self.heuristic_report = report
        logger.info("[%s] heuristic pinch design: %s", self.name, report)
        if report["time_limited"]:
            logger.warning(
                "[%s] Heuristic pinch design reached its %g s time limit; "
                "it keeps the networks found so far: %d.",
                self.name,
                backend.HEURISTIC_STAGE_TIME_LIMIT,
                len(networks),
            )
        if not networks:
            raise ValueError(
                "No heuristic pinch design proposal could be realised as a network."
            )
        first, *rest = networks
        self.above, self.below, self.case = first.above, first.below, first.case
        self.pdm_variants = rest

    def _cheapest_utility_sides(self, name: str, template, realised: list) -> list:
        """A side's realised proposals, after one that buys cheaper utility.

        A proposal draws its matches before the utilities are placed, so its
        streams may have to take a dearer level than the side needs. When every
        proposal of a side placed by price does, the side is solved again with
        all its matches open, then for the fewest units, and goes before the
        proposals if its utilities cost less. They stay: cheaper utility may
        take more exchangers, and the networks are ranked by total cost.

        A stream takes one level more in series for each stage, so while the
        utilities still cost more than they need to, the side gets one stage
        more, up to one for each level with a target beyond the first.
        """

        # As a share of the cost, above the gap the solver stops at.
        dearer = 1e-4
        floor = template.least_utility_cost() if realised else None
        if floor is None:
            return realised
        drawn = min(_minimum_utility_cost(side) for side in realised)
        if drawn <= floor + dearer * abs(floor):
            return realised
        factory = self._model_factory(
            getattr(self, "_model_factories", None),
            "pinch_design_method",
            default="PinchDecompModel",
        )
        decomposition = self.pinch_decompositions[name]
        targets = f"{'hot' if name == 'above' else 'cold'}_utility_level_targets"
        by_level = zip(*(getattr(t, targets) for t in decomposition.period_targets))
        levels = sum(max(duties) > self.tol for duties in by_level)
        cheapest = None
        for stages in range(template.S, template.S + max(levels, 1)):
            side = factory(
                **(
                    self._side_args(name)
                    | {
                        "name": f"{name} pinch {self.dTmin} cheapest utility "
                        f"{stages} stages",
                        "pinch_loc": name,
                        "minimisation_goal": template.minimisation_goal,
                        "utility_cost_floor": floor,
                        "pinch_decomposition": decomposition.model_copy(
                            update={
                                "S": stages,
                                "K": stages + 1,
                                "manual_stage_selection": (stages, stages),
                            }
                        ),
                        "stage_selection": [stages, stages],
                        "solver_options": _with_time_limit(
                            self.solver,
                            self.args.get("solver_options"),
                            seconds=backend.HEURISTIC_SIDE_TIME_LIMIT,
                        ),
                    }
                )
            )
            side.failure_log_level = logging.DEBUG
            side.optimise(print_output=False)
            if (
                side.solver_run.termination_condition
                in backend.LIMIT_TERMINATION_CONDITIONS
            ):
                # The others stand, and with more stages it would take longer.
                _cleanup_model(side)
                break
            if (
                side.mSuccess != 1
                or not side.solver_run.converged
                or _minimum_utility_cost(side) >= drawn - dearer * abs(drawn)
            ):
                _cleanup_model(side)
                continue
            if cheapest is not None:
                _cleanup_model(cheapest)
            cheapest = side
            drawn = _minimum_utility_cost(side)
            if drawn <= floor + dearer * abs(floor):
                break
        if cheapest is None:
            return realised
        return [self._fewest_units_side(name, cheapest), *realised]

    def _realise_proposals(
        self, name: str, proposals, alternates, report, deadline: float
    ) -> list:
        """Realise a side's proposals, keeping the first of each repeat.

        Past ``deadline`` it stops once a side is realised; holding the
        utility levels, it also stops after one more try, so that the side
        drops its levels.
        """

        holding = bool(self._side_args(name).get("hold_utility_levels"))
        realised = []
        first_by_topology: dict[tuple, Any] = {}
        tried_late = False
        for rank, proposal in enumerate(proposals):
            if time.monotonic() >= deadline:
                if realised or (holding and tried_late):
                    report["time_limited"] = True
                    break
                tried_late = True
            side = self._realise_side(name, proposal, rank)
            if side is None:
                continue
            # Proposals often realise the same side network, and every
            # pairing of a repeat would amalgamate into a repeated network:
            # pair the first. A repeat may differ in duties, so it stands in
            # only where the first's pairing fails.
            topology = _side_topology(side)
            if topology in first_by_topology:
                alternates[id(first_by_topology[topology])].append(side)
                report["repeated_sides"][name] += 1
                continue
            first_by_topology[topology] = side
            alternates[id(side)] = []
            realised.append(side)
        return realised

    def _verified_heuristic_variant(self, above, below, alternates):
        """Amalgamate a side pair, or failing that a pair of their repeats.

        Repeats share a side's matches but may differ in duties, so one may
        amalgamate where the side does not. They cost nothing until a pairing
        fails.
        """

        for stand_in_above, stand_in_below in product(
            [above, *alternates.get(id(above), [])],
            [below, *alternates.get(id(below), [])],
        ):
            variant = self._pdm_variant(stand_in_above, stand_in_below)
            if variant is not None and variant.case.verify()[0]:
                return variant
        return None

    def _realise_side(self, name: str, proposal, rank: int):
        """Solve one side proposal, or return ``None`` if it cannot be.

        A side with staged heaters and coolers gets one more, empty, stage at
        its pinch end, where a level nearest the pinch can serve. A side
        holding its utility levels is solved with each level at its target;
        failing that, within ``LOAD_FRACTION_TOLERANCE`` of it, the fraction
        of a load the proposal counts as met.
        """

        from ..heuristic.enumeration import LOAD_FRACTION_TOLERANCE

        template = getattr(self, name)
        stages = proposal.stages
        restriction = proposal.z_restriction(
            hot_count=template.I,
            cold_count=template.J,
            hot_utilities=template.NHU,
            cold_utilities=template.NCU,
        )
        bands: list[dict] = [{}]
        side_args = self._side_args(name)
        if side_args.get("staged_utilities"):
            stages, restriction = _with_pinch_end_stage(name, stages, restriction)
        if side_args.get("hold_utility_levels"):
            bands.append({"level_band": LOAD_FRACTION_TOLERANCE})
        for band in bands:
            side = self._solved_side(name, rank, stages, restriction, band)
            if side is not None:
                return side
        return None

    def _solved_side(self, name: str, rank: int, stages: int, restriction, band):
        factory = self._model_factory(
            getattr(self, "_model_factories", None),
            "pinch_design_method",
            default="PinchDecompModel",
        )
        try:
            side = factory(
                **(
                    self._side_args(name)
                    | {
                        "name": f"{name} pinch {self.dTmin} heuristic {rank}",
                        "pinch_loc": name,
                        "minimisation_goal": (
                            "hot utility" if name == "above" else "cold utility"
                        ),
                        "pinch_decomposition": self.pinch_decompositions[
                            name
                        ].model_copy(
                            update={
                                "S": stages,
                                "K": stages + 1,
                                "manual_stage_selection": (stages, stages),
                            }
                        ),
                        "stage_selection": [stages, stages],
                        "solver_options": _with_time_limit(
                            self.args["solver"],
                            self.args.get("solver_options"),
                            seconds=backend.HEURISTIC_SIDE_TIME_LIMIT,
                        ),
                        "z_restriction": restriction,
                    }
                    | band
                )
            )
        except (
            ValueError,
            MissingSynthesisDependencyError,
            MissingSynthesisSolverError,
        ) as exc:
            # A side that is not linear needs Couenne, which may be missing.
            logger.debug("Heuristic %s proposal %d not built: %s", name, rank, exc)
            return None
        # A proposal the side model cannot solve is dropped by design.
        side.failure_log_level = logging.DEBUG
        side.optimise(print_output=False)
        # A side stopped at its time limit may miss its minimum utility.
        if side.mSuccess != 1 or not side.solver_run.converged:
            _cleanup_model(side)
            return None
        # The amalgamated network is built with the above side's restriction,
        # which must be the problem's, not this side's stage grid.
        side.z_restriction = self.args["z_restriction"]
        return side

    def _pdm_variant(
        self, above, below
    ) -> "InternalHeatExchangerNetworkProblem | None":
        variant = copy.copy(self)
        variant.above, variant.below = above, below
        variant.pdm_variants = []
        try:
            variant.case = above.amalgamate_networks(below_case=below, above_case=above)
        except ValueError:
            return None
        unreduced = variant.case
        try:
            variant._carry_unconverged_side_solve()
            variant.case.get_post_process()
            # A variant is a minimum-utility network: drop only its empty
            # stages, not ones whose recovery would go to utility.
            variant.case = variant.remove_unused_stages(variant.case, empty_only=True)
        finally:
            _cleanup_model(unreduced)
            _cleanup_model(variant.case)
        return variant if variant.case.mSuccess == 1 else None

    def _carry_unconverged_side_solve(self) -> None:
        # The amalgamated model is built, not solved, so its own solver run
        # says nothing about the sides' convergence.
        for side in (self.above, self.below):
            side_run = getattr(side, "solver_run", None)
            if side.side_required and not getattr(side_run, "converged", True):
                case_run = getattr(self.case, "solver_run", None)
                self.case.solver_run = (
                    side_run
                    if case_run is None
                    else replace(
                        case_run,
                        termination_condition=side_run.termination_condition,
                    )
                )
                return

    def remove_unused_stages(self, case, *, empty_only: bool = False) -> StageWiseModel:
        """Apply the source stage-utilisation reduction after PDM/TDM solves.

        Stages carrying less than the utilisation threshold of the recovery
        are removed and the reduced network re-solved. With ``empty_only``
        only stages with no recovery go, so the network keeps its utility.
        Reduction only simplifies a solved network, so without a solver for
        the reduced model the case is kept.
        """

        try:
            return self._reduce_stages(case, empty_only=empty_only)
        except (MissingSynthesisDependencyError, MissingSynthesisSolverError) as exc:
            logger.warning("[%s] stages not reduced: %s", case.name, exc)
            return case

    def _reduce_stages(self, case, *, empty_only: bool) -> StageWiseModel:
        if case.mSuccess != 1:
            return case
        if getattr(case, "staged_utilities", False):
            # The reduced model neither relocates staged heaters and coolers
            # nor holds utility levels (its re-solve would pick them by
            # price), so a network that holds them keeps its stages.
            return case

        active_stages = self._get_active_stages(
            case, threshold=0.0 if empty_only else None
        )
        if not active_stages:
            # No stage reaches the threshold: still drop the empty ones.
            active_stages = self._get_active_stages(case, threshold=0.0)
        if not active_stages or len(active_stages) == case.S:
            return case

        peak_recovery = _peak_recovery_duties(case)
        active_locations = [
            [[None for _k in range(len(active_stages))] for _j in range(case.J)]
            for _i in range(case.I)
        ]
        for new_k, old_k in enumerate(active_stages):
            for i in range(case.I):
                for j in range(case.J):
                    active_locations[i][j][new_k] = (
                        1 if peak_recovery[i][j][old_k] > case.tol else 0
                    )

        heaters_in_use = _used_in_any_period(case, "Q_h")
        coolers_in_use = _used_in_any_period(case, "Q_c")
        try:
            # HiGHS for a linear reduced model, Ipopt for the others.
            backend.require_solver_backend("highs")
            solver = "highs"
        except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
            solver = "ipopt-pyomo"
        f_case = StageWiseModel(
            name=f"reduced-{case.name}",
            framework=case.framework,
            solver=solver,
            solver_arrays=case.solver_arrays,
            stages=len(active_stages),
            dTmin=case.dTmin,
            # Relaxed: an allowed heater or cooler is fixed in use, so keep
            # only those the solved case uses in some period.
            z_restriction=[
                active_locations,
                heaters_in_use,
                coolers_in_use,
            ],
            min_dqda=case.min_dqda,
            # With a choice of utilities a duty goal can move load to a dearer
            # utility at the same duty: hold the cost instead.
            minimisation_goal=(
                "utility costs"
                if case.minimisation_goal in _UTILITY_DUTY_GOALS
                and (case.NHU > 1 or case.NCU > 1)
                else case.minimisation_goal
            ),
            non_isothermal_model=case.non_isothermal_model,
            integers=False,
            tol=case.tol,
            solver_options=getattr(case, "solver_options", None),
        )

        for new_k, old_k in enumerate(active_stages):
            for i in range(case.I):
                for j in range(case.J):
                    q_val = (
                        _value(case.Q_r[i][j][old_k])
                        if _value(case.Q_r[i][j][old_k]) > case.tol
                        else 0.0
                    )
                    _assign(f_case.Q_r[i][j][new_k], q_val)
                    # Shared across periods: a match used in any period is on.
                    _assign_binary(f_case.z[i][j][new_k], active_locations[i][j][new_k])
                    _assign(
                        f_case.theta_1[i][j][new_k], _value(case.theta_1[i][j][old_k])
                    )
                    _assign(
                        f_case.theta_2[i][j][new_k], _value(case.theta_2[i][j][old_k])
                    )

                    if case.non_isothermal_model:
                        _assign(f_case.X[i][j][new_k], _value(case.X[i][j][old_k]))
                        _assign(f_case.Y[j][i][new_k], _value(case.Y[j][i][old_k]))
                        _assign(
                            f_case.T_h_out_x[i][j][new_k],
                            _value(case.T_h_out_x[i][j][old_k]),
                        )
                        _assign(
                            f_case.T_c_out_y[j][i][new_k],
                            _value(case.T_c_out_y[j][i][old_k]),
                        )

        reduced_boundaries = [0] + [stage + 1 for stage in active_stages]
        for i in range(case.I):
            for new_k, old_k in enumerate(reduced_boundaries):
                _assign(f_case.T_h[i][new_k], _value(case.T_h[i][old_k]))

        for j in range(case.J):
            for new_k, old_k in enumerate(reduced_boundaries):
                _assign(f_case.T_c[j][new_k], _value(case.T_c[j][old_k]))

        for duties, flags, source, in_use in (
            (f_case.Q_c, f_case.z_cu, case.Q_c, coolers_in_use),
            (f_case.Q_h, f_case.z_hu, case.Q_h, heaters_in_use),
        ):
            for index, row in enumerate(source):
                for u, duty in enumerate(row):
                    _assign(duties[index][u], _value(duty))
                    _assign_binary(flags[index][u], in_use[index][u])

        if f_case.solver == "highs" and not f_case.m.is_linear():
            f_case.solver = "ipopt-pyomo"
            f_case.solver_run = backend.configure_pyomo_solver(
                f_case.m,
                f_case.solver,
                solver_options=_ipopt_time_limit(getattr(case, "solver_options", None)),
            )
        f_case.TAC_model = case.TAC_model
        f_case.TAC = case.TAC
        f_case.solve_time = case.solve_time
        f_case.mSuccess = case.mSuccess

        f_case.optimise(print_output=False)
        # Reduction only simplifies the solved network: keep the original
        # unless the reduced one solves, passes the same checks, and costs
        # and uses no more utility than it.
        if (
            f_case.mSuccess != 1
            or not f_case.verify()[0]
            or not _no_worse(f_case, case)
        ):
            return case
        if not case.solver_run.converged:
            # The reduced network rests on the same unproven solve.
            f_case.solver_run = replace(
                f_case.solver_run,
                termination_condition=case.solver_run.termination_condition,
            )
        return f_case

    def _get_active_stages(self, case, *, threshold: float | None = None) -> list[int]:
        peak_recovery = _peak_recovery_duties(case)
        q_total = sum(
            peak_recovery[i][j][k]
            for i in range(case.I)
            for j in range(case.J)
            for k in range(case.S)
        )
        if q_total <= 0.0:
            # No recovery to apportion: keep the stage layout unchanged.
            return list(range(case.S))
        q_per_stage = [
            sum(peak_recovery[i][j][k] for i in range(case.I) for j in range(case.J))
            for k in range(case.S)
        ]
        if threshold is None:
            threshold = self._utilisation_threshold(case.S)
            return [
                k
                for k, q_stage in enumerate(q_per_stage)
                if q_stage / q_total * 100 >= threshold
            ]
        return [k for k, q_stage in enumerate(q_per_stage) if q_stage > case.tol]

    def _utilisation_threshold(self, stage_count: int) -> float:
        if stage_count <= 3:
            return 0.1
        if stage_count <= 5:
            return 5.0
        if stage_count <= 8:
            return 8.0
        return 10.0

    def _model_factory(
        self,
        model_factories: Mapping[str, Any] | None,
        factory_name: str,
        *,
        default: str,
    ) -> Any:
        if model_factories and factory_name in model_factories:
            return model_factories[factory_name]
        if default == "PinchDecompModel":
            from .pinch_decomposition import PinchDecompModel

            return PinchDecompModel
        if default == "StageWiseModel":
            return StageWiseModel
        raise ValueError(f"Unknown heat exchanger network model factory {default!r}.")


def _no_worse(reduced, case) -> bool:
    """Whether ``reduced`` costs no more than ``case`` and uses no more of
    either utility in any period (within ``case.tol`` or 1e-6 relative)."""

    def within(new, old) -> bool:
        return float(new) <= float(old) + max(case.tol, 1e-6 * abs(float(old)))

    if not within(reduced.TAC, case.TAC):
        return False
    for name in ("Q_hu_by_utility_by_period", "Q_cu_by_utility_by_period"):
        new, old = getattr(reduced, name, None), getattr(case, name, None)
        if new is None or old is None:
            continue
        for period_new, period_old in zip(new, old, strict=True):
            if not within(sum(period_new), sum(period_old)):
                return False
    return True


def _start_from_side(sparse, side) -> None:
    """Start ``sparse`` at ``side``'s solution with its unused units off.

    Both models have the same superstructure, so their variables line up.
    Fixing the unused binaries at zero keeps the re-solve to the side's own
    matches, and the solution is a feasible warm start for it.
    """

    # The side's interior approach cuts were added as it solved; the sparse
    # model gets them too, so it cannot re-admit a crossing and the two
    # models' variables line up.
    replay_interior_cuts(sparse, side)
    for target, source in zip(
        sparse.m.variables,
        side.m.variables,
        strict=True,
    ):
        target.set_value(source.value, skip_validation=True)
    # Binaries the solver left off, read from the copied values: a match
    # with a tiny duty is still on, so the start is exactly feasible.
    for grid, indices in _equations_unit_indices(sparse).items():
        for index in indices:
            binary = getattr(sparse, grid)
            for position in index:
                binary = binary[position]
            # A disallowed match's binary is the plain number 0.0 already.
            if binary.__class__ is float:
                continue
            if not binary.fixed and (binary.value or 0.0) < 0.5:
                binary.fix(0)
    sparse.m.warm_start = True


def _sliced_restriction(restriction: list, before, after) -> list:
    """``[z, z_hu, z_cu]`` on sliced utility axes: each slice as its parent."""

    recovery, heaters, coolers = restriction
    slices = utility_slices(after)

    def columns(side: str) -> list[int]:
        axis = f"{side}_utilities"
        index = before.axis_maps[axis]
        return [
            index[slices.get(axis, {}).get(name, [name])[0]]
            for name in after.utility_identities[axis]
        ]

    hot, cold = columns("hot"), columns("cold")
    return [
        recovery,
        None if heaters is None else [[row[u] for u in hot] for row in heaters],
        None if coolers is None else [[row[u] for u in cold] for row in coolers],
    ]


def _with_pinch_end_stage(name: str, stages: int, restriction: list):
    """A side proposal with one more, empty, stage at its pinch end.

    A staged heater (or cooler) there serves the level nearest the pinch.
    Cold streams enter the above side at the pinch, after its last stage;
    hot streams enter the below side at the pinch, before its first.
    """
    recovery, heaters, coolers = restriction
    empty = [0]
    recovery = [
        [
            (list(by_k) + empty) if name == "above" else (empty + list(by_k))
            for by_k in row
        ]
        for row in recovery
    ]
    return stages + 1, [recovery, heaters, coolers]


def _ipopt_time_limit(options) -> dict[str, float] | None:
    """The time limit in a solver's options, under any supported solver's
    key (``backend.TIME_LIMIT_OPTIONS``, or Ipopt's own), as Ipopt's
    ``max_wall_time``; the solver's other options do not apply to Ipopt."""

    if not isinstance(options, Mapping):
        return None
    keys = (*dict.fromkeys(backend.TIME_LIMIT_OPTIONS.values()), *_IPOPT_TIME_LIMITS)
    for key in keys:
        seconds = options.get(key)
        if seconds is not None:
            return {"max_wall_time": float(seconds)}
    return None


# Ipopt's own time limits, wall clock first.
_IPOPT_TIME_LIMITS = ("max_wall_time", "max_cpu_time")


def _with_time_limit(
    solver: str, options, *, seconds: float = backend.FEWEST_UNITS_TIME_LIMIT
) -> Any:
    """The PDM solver options with a time limit added.

    The fewest-units limit applies to every fewest-units and minimum-unit
    solve; the primary sides take ``backend.PDM_TIME_LIMIT``, heuristic
    side proposals ``backend.HEURISTIC_SIDE_TIME_LIMIT``, thermal
    derivative tasks ``backend.TDM_TIME_LIMIT`` and evolution tasks
    ``backend.EVOLUTION_TIME_LIMIT``.

    A limit the user set is kept, as are options given as option lines.
    """

    name = backend.TIME_LIMIT_OPTIONS.get(solver)
    if name is None or not (options is None or isinstance(options, Mapping)):
        return options
    return {name: seconds, **dict(options or {})}


def _side_units(side) -> int:
    """A side's unit count; a side not on this side of the pinch has none."""

    return int(side.n_units) if side.side_required and side.mSuccess == 1 else 0


def _peak_recovery_duties(case) -> list:
    """Return each match's largest duty over the periods, ``[hot][cold][stage]``.

    ``Q_r`` is period 0's; a stage or match used only in a later period
    still belongs in the reduced network.
    """
    by_period = getattr(case, "Q_r_by_period", None) or [case.Q_r]
    return [
        [
            [
                max(_value(period[i][j][k]) for period in by_period)
                for k in range(case.S)
            ]
            for j in range(case.J)
        ]
        for i in range(case.I)
    ]


def _side_topology(side) -> tuple:
    """A solved side's network: its recovery matches, numbered over the
    stages that carry recovery, the heaters and coolers it uses, and
    whether it leaves a stage empty.

    Stage reduction re-solves only a pairing with an empty stage, which can
    rebalance duties into another network, so a side with an empty stage
    does not repeat one without.
    """

    peak = _peak_recovery_duties(side)
    used = [
        k
        for k in range(side.S)
        if any(peak[i][j][k] > side.tol for i in range(side.I) for j in range(side.J))
    ]
    matches = tuple(
        (i, j, position)
        for position, k in enumerate(used)
        for i in range(side.I)
        for j in range(side.J)
        if peak[i][j][k] > side.tol
    )
    heaters = _used_in_any_period(side, "Q_h")
    coolers = _used_in_any_period(side, "Q_c")
    return (
        matches,
        tuple(map(tuple, heaters)),
        tuple(map(tuple, coolers)),
        len(used) < side.S,
        _staged.staged_units_on(side),
    )


def _used_in_any_period(case, name: str) -> list[list[int]]:
    """Flag each (stream, utility) unit with duty in any period.

    ``Q_h`` and ``Q_c`` are period 0's ``[stream][utility]`` duties.
    """
    by_period = getattr(case, f"{name}_by_period", None) or [getattr(case, name)]
    return [
        [
            1 if any(_value(period[index][u]) > case.tol for period in by_period) else 0
            for u in range(len(row))
        ]
        for index, row in enumerate(by_period[0])
    ]


# Goals that minimise utility duty, which a utility choice turns into cost.
_UTILITY_DUTY_GOALS = frozenset({"hot utility", "cold utility", "total utility"})


def _sound_side(side: Any, primary: Any) -> bool:
    """Whether a minimum-unit solve gave a usable side.

    It must have converged, or be a HiGHS solve stopped at its limit with an
    incumbent, and hold the primary's utility: a solver stopped at a limit
    can report success with a point that is not a solution.
    """

    if side.mSuccess != 1:
        return False
    if not (side.solver_run.converged or side.solver == "highs"):
        return False
    utility, start = _total_utility_duty(side), _total_utility_duty(primary)
    return utility <= start * (1.0 + 1e-6) + primary.tol


def _replaces(sparse: Any, side: Any) -> bool:
    """Whether a fewest-units re-solve may replace the side it started from.

    It must have converged, or be a HiGHS solve stopped at its time limit
    (accepted only with an incumbent), and have no more units and no more
    utility than the side. A solver stopped at a limit can report success
    with a point that is not a solution.
    """

    if sparse.mSuccess != 1:
        return False
    if not (sparse.solver_run.converged or sparse.solver == "highs"):
        return False
    if sparse.n_units > side.n_units:
        return False
    utility, start = _total_utility_duty(sparse), _total_utility_duty(side)
    return utility <= start * (1.0 + 1e-6) + side.tol


def _total_utility_duty(side: Any) -> float:
    return sum(
        _value(duty)
        for grids in (side.Q_h_by_period, side.Q_c_by_period)
        for grid in grids
        for row in grid
        for duty in row
    )


def _minimum_utility_cost(side: Any) -> float:
    """A solved side's minimum utility cost, kept across a fewest-units swap."""
    return getattr(side, "minimum_utility_cost", side.solver_run.objective_value)


def _cleanup_model(model: Any) -> None:
    if model is not None:
        backend.cleanup_model_run_directory(getattr(model, "m", None))


def _assign(variable: Any, value: float) -> None:
    _set_value(None, variable, value)


def _assign_binary(variable: Any, value: float) -> None:
    _assign_value(variable, 1 if value > 0 else 0)
