"""Total site heat exchanger network design.

The ``DesignAccessor`` methods that design one network for a site of several
process zones, each process designed against the site's utility levels.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Mapping, Sequence

from ....domain.configuration_fields import _site_level_counts
from ....domain.enums import ZoneType
from ..arguments import (
    split_runtime_and_configuration_options,
    temporary_zone_configuration,
)
from ..output.design_view import HeatExchangerNetworkDesignView
from ._design_common import (
    inner_design_runs,
    warned_of_default_utilities,
)

# Ranked networks each process offers a site design: enough to hold its best
# at every multiplier of the widest search.
_SITE_POOL = 50


class _SiteDesign:
    """DesignAccessor's total site design methods."""

    def total_site_heat_exchanger_network(
        self,
        *,
        width: int | None = None,
        depth: int | None = None,
        options: Mapping[str, Any] | None = None,
        levels: str | None = None,
        level_counts: Sequence[int] | None = None,
        placement: Mapping[str, Any] | None = None,
        heat_pump: str | Mapping[str, Any] | None = None,
        heat_pump_cost: float = 0.0,
    ) -> HeatExchangerNetworkDesignView:
        """Design one network for a site of several process zones.

        Each process zone (an immediate subzone of type ``Process Zone``) is
        designed alone with the pinch design method at the search width's
        dt_cont multipliers twice: with its utility levels chosen by price,
        and held at the duties targeting gives them. At each multiplier the
        fewest-unit network of each run (then the lowest total annual cost)
        is joined, one per process, into a lowest-cost and a level-held site
        seed, and network evolution refines the seeds as one problem: heat
        is recovered only between streams of one process, and the model
        carries the site utility balance, so the site pays only for its net
        utility use. By default (``HENS_SITE_LEVEL_HOLDS`` ``"relaxed"``) no
        process's utility levels are held, and the balance prices what each
        process takes; ``"fixed"`` keeps each level at its seed's duty and
        ``"at_least"`` at or above it. The joined process networks are
        ranked with the evolved ones. There is no thermal derivative step.

        ``depth`` sets the evolution's breadth as in
        ``heat_exchanger_network``, and at 2 and above the MILP pinch
        design method joins the heuristic for the process networks.

        On a multiperiod site each process is designed over every period at
        once (design basis ``"all"``), so its levels carry their targeted
        duty in each period, and the evolution holds them per period with
        one area per exchanger over all periods; no fit to the periods
        follows.

        ``levels`` (``HENS_SITE_LEVELS``) ``"given"`` designs with the case's
        utilities. ``"placed"`` places the site's levels by utility placement
        (``placement`` holds its options) once per count in ``level_counts``
        (``HENS_SITE_LEVEL_COUNTS``, default 2 to 5), each level serving
        heating and cooling, designs the site with each set, and selects the
        cheapest design. A count whose placement is infeasible or whose
        design fails is skipped. The result ranks every network of each
        designed count by site cost, each tagged
        ``summary_metrics["utility_level_count"]``, and its provenance
        records every count (``HENS_SITE_LEVEL_SWEEP``).
        ``HENS_SITE_LEVEL_EARLY_STOP`` ends the sweep once two designed
        counts in a row cost more than the cheapest before them. The
        cheapest count's design is then refined by level-temperature moves:
        each placed level (a main, its hot and cold utility of one name)
        moves up or down by ``HENS_SITE_LEVEL_STEP`` (default 5 K) within
        the levels' order and the streams' temperatures, the site is evolved
        again with each process's levels re-targeted, and a move is kept
        only on a lower site cost; the step halves down to
        ``HENS_SITE_LEVEL_STEP_MIN`` (1 K); each set of level positions is
        designed once. The moves are recorded as
        ``HENS_SITE_LEVEL_MOVES``. ``HENS_SITE_TIME_LIMIT`` (seconds, default
        none) bounds the call: once it runs out no further count or move is
        started, every network evolution it started keeps the best network
        it has found, and the cheapest design so far is returned; the case's
        given levels are designed first and the first count always follows.
        A ``"given"`` design ignores ``level_counts`` and ``placement`` and
        warns when either is set. ``HENS_SITE_LETDOWN_PRICE`` ($/MWh, default
        0) prices heat the site balance lets down to a colder level.

        ``heat_pump`` (a cycle name or a mapping as for
        ``heat_exchanger_network``) adds a utility heat pump, one that heats
        and cools the site's utility levels, never process streams: the
        site is designed without it and, at each dt_cont multiplier and
        load (1.0, 0.75 and 0.5 of its full load unless ``load`` is given),
        at ``levels``' ``minimum_approach_temperature``, else
        ``HPR_DT_CONT``, with its condenser and evaporator as zones of the site
        (``with_heat_pump_streams``), and every network is ranked by its
        site cost with the machine's electricity and compressor
        (``heat_pump_cost``, $ per kW of condenser capacity). On a site with
        several periods the machine is a shared design, its zones written
        per period.
        """
        from ...workflows.site_level_moves import move_seed, refine_selected
        from ...workflows.site_levels import (
            given_levels_run,
            level_sweep_view,
            run_level_counts,
            select_level_count,
        )

        self._require_no_site_within()
        processes = self._process_zones()
        if len(processes) < 2:
            raise ValueError(
                "a site network needs more than one process zone; design a "
                "single process with heat_exchanger_network()."
            )
        from ....analysis.heat_exchanger_networks.execution.executor import (
            current_evolution_deadline,
            evolution_deadline,
        )

        # Every evolution the call starts stops at the limit (review
        # finding 49); a wall-clock time, as worker processes read it. A
        # call made within another's (a heat pump design's variants) keeps
        # the earlier deadline, so the limit bounds the outer call.
        limit = self._effective_hens(options).site_time_limit
        wall_deadline = min(
            (
                deadline
                for deadline in (
                    current_evolution_deadline(),
                    None if limit is None else time.time() + limit,
                )
                if deadline is not None
            ),
            default=None,
        )
        if heat_pump is not None:
            from ....analysis.heat_exchanger_networks.execution.search import (
                resolve_search,
            )
            from ...workflows.heat_pump_design import design_with_heat_pump

            _runtime, configuration = self._arguments(
                options=options, period_id=None, width=width, depth=depth
            )
            hens = self._effective_hens(configuration)
            with evolution_deadline(wall_deadline), inner_design_runs():
                view = design_with_heat_pump(
                    self._problem,
                    heat_pump,
                    cost_per_kw=heat_pump_cost,
                    max_exchangers=hens.heat_pump_stream_exchangers,
                    multipliers=resolve_search(hens).dt_cont_multipliers,
                    arguments=dict(
                        width=width,
                        depth=depth,
                        options=options,
                        levels=levels,
                        level_counts=level_counts,
                        placement=placement,
                    ),
                    placement="utility",
                )
            return warned_of_default_utilities(view)
        hens = self._effective_hens(options)
        levels = hens.site_levels if levels is None else levels
        if levels == "given":
            ignored = [
                name
                for name, value in (
                    ("level_counts", level_counts),
                    ("placement", placement),
                )
                if value is not None
            ]
            if ignored:
                warnings.warn(
                    'levels="given" designs with the case\'s utilities in one '
                    "design and ignores "
                    + ", ".join(ignored)
                    + '; use levels="placed".',
                    UserWarning,
                    stacklevel=2,
                )
            with evolution_deadline(wall_deadline), inner_design_runs():
                view = self._site_design(width=width, depth=depth, options=options)
            return warned_of_default_utilities(view)
        if levels != "placed":
            raise ValueError('levels must be "given" or "placed".')
        deadline = (
            None
            if wall_deadline is None
            else time.monotonic() + (wall_deadline - time.time())
        )

        def expired() -> bool:
            return time.monotonic() >= deadline

        counts = tuple(
            hens.site_level_counts
            if level_counts is None
            else _site_level_counts("level_counts", level_counts)
        )
        # Every evolution started below stops at the limit too.
        with evolution_deadline(wall_deadline), inner_design_runs():
            # The case's own levels are a candidate too; their design is the
            # problem's own, kept as its design only if it wins. Designed
            # first, so a sweep that runs out of time still has it.
            before = self._problem._results
            previous = None if before is None else before.design
            given = given_levels_run(
                lambda: self._site_design(width=width, depth=depth, options=options),
                expired=None if deadline is None else expired,
            )
            # Levels are placed, and moved, at the prices and factors of the
            # call, which the designs are made at.
            _runtime, configuration = split_runtime_and_configuration_options(options)
            root = self._problem._require_prepared_root_zone()
            with temporary_zone_configuration(root, configuration):
                runs = run_level_counts(
                    self._problem,
                    counts,
                    design=lambda case: case.design._site_design(
                        width=width, depth=depth, options=options
                    ),
                    early_stop=hens.site_level_early_stop,
                    placement=placement,
                    expired=None if deadline is None else expired,
                )
                runs, moves = refine_selected(
                    runs,
                    evaluate=lambda case, view: case.design.network_evolution(
                        [move_seed(case, view.selected_network)],
                        options=options,
                        width=width,
                        depth=depth,
                    ),
                    step=hens.site_level_step,
                    step_min=hens.site_level_step_min,
                    expired=None if deadline is None else expired,
                    given=self._problem,
                )
        runs = (*runs, given)
        # The given design may have made the problem's results.
        results = self._problem._results
        if results is not None:
            winner = select_level_count(runs)
            # The sweep's result gathers every count's networks; the cache
            # keeps the given design as designed, or the previous one.
            results.design = (
                winner.view.result.model_copy(deep=True) if winner.given else previous
            )
        with temporary_zone_configuration(root, configuration):
            view = level_sweep_view(
                self._problem,
                runs,
                settings={
                    **dict(options or {}),
                    "HENS_SITE_LEVELS": "placed",
                    "HENS_SITE_LEVEL_COUNTS": list(counts),
                    "placement": dict(placement or {}),
                    "HENS_SITE_LEVEL_MOVES": [move.row() for move in moves],
                },
            )
        return warned_of_default_utilities(view)

    def _site_design(self, *, width, depth, options) -> HeatExchangerNetworkDesignView:
        """The site design with the case's utilities (``levels="given"``)."""
        from ....analysis.heat_exchanger_networks.errors import WorkflowContractError
        from ....analysis.heat_exchanger_networks.execution.search import (
            resolve_search,
        )
        from ....analysis.heat_exchanger_networks.site import site_seeds
        from ....analysis.heat_exchanger_networks.solver.arrays import (
            check_forbidden_matches,
        )
        from ....analysis.heat_exchanger_networks.solver.dependencies import (
            MissingSynthesisDependencyError,
            MissingSynthesisSolverError,
        )

        processes = self._process_zones()
        _runtime, configuration = self._arguments(
            options=options, period_id=None, width=width, depth=depth
        )
        hens = self._effective_hens(configuration)
        search = resolve_search(hens)
        process_options = {
            **configuration,
            # Read on the whole site, so a name two processes share is
            # refused rather than held in both; each takes its own pairs.
            "HENS_FORBIDDEN_MATCHES": check_forbidden_matches(
                self._problem, hens.forbidden_matches
            ),
            "HENS_SEARCH_DEPTH": 0,
            "HENS_PDM_MILP": search.milp,
            # Over every period, so each level holds its duty per period.
            "HENS_DESIGN_BASIS": "all",
            # Rating at a margin re-prices the network and drops its levels.
            "HENS_OVERDESIGN_PERCENTAGE": None,
        }

        # A process outcome, kept as the pattern for a joined network's
        # outcome should the site evolution fail.
        templates: list = []

        def pool(name: str, placement: str):
            outcomes = self.heat_exchanger_network(
                zone=name,
                options=process_options | {"HENS_UTILITY_PLACEMENT": placement},
            ).top(_SITE_POOL)
            templates.extend(outcomes[:1])
            return tuple(outcome.network for outcome in outcomes)

        # Levels chosen by price (the lowest cost) and held at their
        # targets: evolution starts from both. A process whose design fails
        # one way takes the other way's networks for it, with a warning.
        ways = {
            "price": "with levels chosen by price",
            "temperature": "with its levels held at their targets",
        }
        priced, held = {}, {}
        for name in processes:
            failure = None
            for designs, placement in ((priced, "price"), (held, "temperature")):
                try:
                    designs[name] = pool(name, placement)
                except (
                    MissingSynthesisDependencyError,
                    MissingSynthesisSolverError,
                ):
                    raise
                except (ValueError, RuntimeError) as exc:
                    failure = (placement, exc)
            if name not in priced and name not in held:
                # The process's own error need not name it (review finding
                # 52); the type is kept for callers that catch it.
                exc = failure[1]
                raise type(exc)(
                    f"The design of process {name} failed by price and by "
                    f"temperature: {exc}"
                ) from exc
            if failure is not None:
                failed, exc = failure
                other = "temperature" if failed == "price" else "price"
                warnings.warn(
                    f"The design of process {name} {ways[failed]} failed "
                    f"({exc}); its design {ways[other]} stands in for it, "
                    "and the site network may cost more.",
                    UserWarning,
                    stacklevel=2,
                )
            priced.setdefault(name, held.get(name))
            held.setdefault(name, priced[name])
        from ....analysis.heat_exchanger_networks.site.seeds import (
            NoSiteRecoveryError,
        )

        try:
            seeds = site_seeds(priced, level_held=held)
        except NoSiteRecoveryError:
            # Linked only through utilities: nothing for evolution to refine.
            return self._joined_process_design(
                priced,
                held,
                None,
                templates,
                configuration,
                message=(
                    "no process recovers heat within itself, so the site is "
                    "linked only through its utilities and there is nothing "
                    "for the site evolution to refine: each process's own "
                    "network is returned, joined into one site network and "
                    "costed by the site utility balance of their utility use."
                ),
            )
        try:
            view = self.network_evolution(
                seeds, options=options, width=width, depth=depth
            )
        except WorkflowContractError as failure:
            # Every evolution task failed. The process networks are verified
            # designs of their own: they are returned, not thrown away.
            return self._joined_process_design(
                priced, held, failure, templates, configuration
            )
        return self._with_joined_networks(view, priced, held, templates, configuration)

    def _with_joined_networks(self, view, priced, held, templates, configuration):
        """The site design with its joined process networks ranked beside
        what the evolution made: they start as the best networks, and an
        evolution that ends dearer than one of them does not replace it."""
        from ....analysis.heat_exchanger_networks.reporting.ranking import (
            rank_unique_network_outcomes,
        )
        from ....analysis.heat_exchanger_networks.results.selection import (
            select_network,
        )

        result = view.result
        result.ranked_networks = (
            *result.ranked_networks,
            *self._joined_outcomes(
                priced,
                held,
                templates,
                configuration,
                run_id=result.run_id,
                skip_unbalanced=True,
            ),
        )
        result.ranked_networks = rank_unique_network_outcomes(result)
        select_network(result)
        if self._problem._results is not None:
            self._problem._results.design = result
        return view

    def _joined_outcomes(
        self,
        priced,
        held,
        templates,
        configuration,
        run_id=None,
        *,
        skip_unbalanced=False,
    ):
        """Each seed's process networks joined into one site network, costed
        by the site utility balance of their own utility use at the call's
        options (``configuration``), as outcomes. Each network takes
        ``run_id`` (the enclosing result's, when given) and the task of the
        outcome it is recorded under, so a result that selects it verifies.
        A network the site balance cannot close (``ValueError``: a level
        beyond its import or dump capacity) is left out. When none closes,
        the first failure is raised, or with ``skip_unbalanced`` nothing is
        returned, as an evolved result stands without them."""
        from ....analysis.heat_exchanger_networks.execution.executor import (
            _site_letdown_price,
        )
        from ....analysis.heat_exchanger_networks.site import joined_process_networks
        from ....analysis.heat_exchanger_networks.site.levels import (
            priced_by_site_balance,
            site_utility_system,
            utility_capacities,
        )
        from ....analysis.heat_exchanger_networks.solver.arrays import (
            named_streams,
            nominal_approach_temperature,
            problem_to_solver_arrays,
        )

        # The problem's own zones, not a copy: the arrays are read off them.
        root = self._problem._require_prepared_root_zone()
        outcomes, unbalanced = [], []
        for network in joined_process_networks(priced, level_held=held):
            with temporary_zone_configuration(root, configuration):
                config = root.config
                arrays = problem_to_solver_arrays(
                    self._problem,
                    nominal_approach_temperature(
                        config, network.summary_metrics["dt_cont_multiplier"]
                    ),
                    # Those of its default utilities the site's target does
                    # not need among them.
                    keep=named_streams(network),
                )
                system = site_utility_system(
                    arrays,
                    capacities=utility_capacities(root),
                    letdown_price=_site_letdown_price(config),
                )
            try:
                priced_network = priced_by_site_balance(network, system)
            except ValueError as failure:
                unbalanced.append(failure)
                continue
            # A task of its own: an export writes each outcome to
            # results/<task_id>.json.
            task = templates[0].task.model_copy(
                update={
                    "task_id": f"{templates[0].task.task_id}-joined-{len(outcomes)}",
                    "run_id": run_id or templates[0].task.run_id,
                }
            )
            network = priced_network.model_copy(
                update={"run_id": run_id or network.run_id, "task_id": task.task_id}
            )
            outcomes.append(
                templates[0].model_copy(
                    update={
                        "task": task,
                        "network": network,
                        "objective_value": network.total_annual_cost,
                    }
                )
            )
        if unbalanced and not outcomes and not skip_unbalanced:
            raise unbalanced[0]
        return tuple(outcomes)

    def _joined_process_design(
        self, priced, held, failure, templates, configuration, *, message=None
    ):
        """The site design when its evolution failed, or ``message`` says
        why there was none: each seed's process networks joined into one
        site network, costed by the site utility balance of their own
        utility use, with a warning."""
        from ....analysis.heat_exchanger_networks.results.selection import (
            select_network,
        )
        from ....contracts.synthesis.result import HeatExchangerNetworkSynthesisResult
        from ..targeting.provenance import make_provenance

        root = self._problem.master_zone
        outcomes = self._joined_outcomes(priced, held, templates, configuration)
        result = HeatExchangerNetworkSynthesisResult(
            network=outcomes[0].network,
            run_id=outcomes[0].network.run_id,
            ranked_networks=outcomes,
        )
        select_network(result)
        with temporary_zone_configuration(root, configuration):
            result.provenance = make_provenance(
                self._problem,
                "design.total_site_heat_exchanger_network",
                root,
                period_ids=tuple(root.period_ids),
                settings={**root.config._values, **configuration},
            )
        if self._problem._results is not None:
            self._problem._results.design = result
        warnings.warn(
            message
            or (
                "the site evolution failed, so each process's own pinch design "
                "network is returned, joined into one site network and costed "
                "by the site utility balance of their utility use; nothing was "
                f"refined across the site ({str(failure)[:300]})."
            ),
            UserWarning,
            stacklevel=4,
        )
        with temporary_zone_configuration(root, configuration):
            inputs = self._view_inputs(root)
        return HeatExchangerNetworkDesignView(
            result, period_weights=self._period_weights(), **inputs
        )

    def _process_zones(self) -> list[str]:
        """The master zone's immediate subzones, each designed as a process.

        As the Total Site target takes them through their Direct
        Integration: a Unit Operation directly under the site is a process
        of its own, so its streams are not left out (finding 29 of the
        2026-12-16 review). A zone without streams is no process.
        """
        return [
            name
            for name, zone in (self._problem.master_zone.subzones or {}).items()
            if len(zone.process_streams)
        ]

    def _require_no_site_within(self) -> None:
        """Refuse a zone with zones of its own that is not a Process Zone (a
        site within the site): the site target takes it through its own
        Total Site result, which no process design holds. Only the site
        design checks; a pooled design takes every stream."""
        for name, zone in (self._problem.master_zone.subzones or {}).items():
            if zone.subzones and str(getattr(zone, "type", "")) != ZoneType.P.value:
                raise ValueError(
                    f"Zone {name!r} is a {zone.type} with zones of its own; a "
                    "site network designs the zones directly under the site "
                    "as processes, so design that site on its own."
                )
