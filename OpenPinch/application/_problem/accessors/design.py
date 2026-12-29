"""Descriptive heat-exchanger-network design workflows."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, Any, Mapping, overload

from ..arguments import (
    restore_zone_settings,
    split_runtime_and_configuration_options,
    stored_zone_settings,
    temporary_zone_configuration,
)
from ..output.design_view import HeatExchangerNetworkDesignView
from ._design_basis import _BasisDesign
from ._design_common import (
    _FITTED_BASES,
    _warn_of_pooling,
    component_electricity,
    default_utilities_beside_given,
    inner_design_runs,
    outcome_with_component_electricity,
    warn_of_a_utility_in_segments,
    warned_of_default_utilities,
    with_component_electricity,
)
from ._design_duties import _DutyDesign
from ._design_finalise import _FinaliseDesign
from ._design_retrofit import _RetrofitDesign
from ._design_site import _SiteDesign

if TYPE_CHECKING:
    from ....analysis.heat_exchanger_networks.results.record import (
        HeatExchangerNetworkRecord,
    )
    from ....domain.zone import Zone
    from ...problem import PinchProblem


# Options a search level sets when they are unset (execution/search.py).
_WIDTH_OPTIONS = ("HENS_DT_CONT_MULTIPLIERS",)
_DEPTH_OPTIONS = (
    "HENS_HEURISTIC_PDM_NETWORKS",
    "HENS_HEURISTIC_PDM_EVOLUTION_SEEDS",
    "HENS_PDM_MILP",
    "HENS_EVM_N_AD_BRANCHES",
    "HENS_EVM_N_RM_BRANCHES",
)


def _set_if_supplied(values: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        values[key] = value


class DesignAccessor(
    _FinaliseDesign, _RetrofitDesign, _DutyDesign, _BasisDesign, _SiteDesign
):
    """Explicit HEN design workflows rooted in one problem."""

    def __init__(self, problem: "PinchProblem") -> None:
        self._problem = problem

    def _arguments(
        self,
        *,
        options: Mapping[str, Any] | None,
        period_id: str | None,
        width=None,
        depth=None,
        dt_cont_multipliers=None,
        derivative_thresholds=None,
        stages=None,
        pack_stages: bool | None = None,
        solver=None,
        max_parallel=None,
        best_solutions=None,
        solve_tolerance=None,
        step: str = "",
        **unknown,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The run settings and the configuration of a call. ``step`` names
        the design step that passes its own keywords on, for the refusal of
        one there is not."""
        for name in unknown:
            raise TypeError(
                f"design.{step}() got an unexpected keyword argument {name!r}"
            )
        if options is not None and not isinstance(options, Mapping):
            raise TypeError("design options must be supplied as a mapping.")
        runtime, configuration = split_runtime_and_configuration_options(options)
        named: dict[str, Any] = {}
        for key, value in (
            ("HENS_SEARCH_WIDTH", width),
            ("HENS_SEARCH_DEPTH", depth),
            ("HENS_DT_CONT_MULTIPLIERS", dt_cont_multipliers),
            ("HENS_DERIVATIVE_THRESHOLDS", derivative_thresholds),
            ("HENS_STAGE_SELECTION", stages),
            ("HENS_MAX_PARALLEL", max_parallel),
            ("HENS_BEST_SOLUTIONS_TO_SAVE", best_solutions),
            ("HENS_SOLVE_TOLERANCE", solve_tolerance),
        ):
            _set_if_supplied(named, key, value)
        if pack_stages is not None:
            if not isinstance(pack_stages, bool):
                raise TypeError("pack_stages must be a bool when supplied.")
            named["HENS_STAGE_PACKING"] = "all" if pack_stages else "none"
        if solver is not None:
            for key in ("HENS_SOLVER_PDM", "HENS_SOLVER_TDM", "HENS_SOLVER_EVM"):
                named[key] = solver
        configuration.update(named)
        # A level asked for in the call, as an argument or in its options,
        # sets the options it governs over the stored ones, unless the call
        # sets them too.
        for level, governed in (
            ("HENS_SEARCH_WIDTH", _WIDTH_OPTIONS),
            ("HENS_SEARCH_DEPTH", _DEPTH_OPTIONS),
        ):
            if level in configuration:
                for key in governed:
                    configuration.setdefault(key, None)
        if period_id is not None:
            runtime["period_id"] = period_id
        return runtime, configuration

    def _run(
        self, service, *, surface, runtime, configuration, **service_kwargs
    ) -> HeatExchangerNetworkDesignView:
        from ....analysis.heat_exchanger_networks.results.record import running
        from ....domain.enums import StreamLoc
        from ..targeting.provenance import make_provenance
        from ..targeting.state import commit_problem, snapshot_problem

        isolated = snapshot_problem(self._problem)
        root = isolated._build_execution_master_zone()
        stored = stored_zone_settings(root)
        with temporary_zone_configuration(root, configuration):
            # The call's own costing, which its emissions are reported at.
            costing = root.config.costing
            filling = nullcontext()
            electricity = None
            if isolated._process_components:
                electricity = component_electricity(
                    isolated, costing, period_id=runtime.get("period_id")
                )
                record = service_kwargs.get("record")
                if record is not None:
                    # The service ranks networks without that electricity in a
                    # record of its own; the caller's takes each one with it.
                    service_kwargs["record"] = None
                    filling = running(
                        record,
                        finalise=partial(
                            outcome_with_component_electricity, **electricity
                        ),
                    )
            with filling:
                result = service(isolated, options=runtime, **service_kwargs)
            if electricity is not None:
                with_component_electricity(result, **electricity)
        # A specialized service may prepare thermal targets transactionally and
        # replace the tree. Restore the stored settings on the committed tree too.
        restore_zone_settings(isolated._master_zone, stored)
        if hasattr(result, "provenance"):
            period_ids = (
                (runtime["period_id"],)
                if runtime.get("period_id") is not None
                else tuple(root.period_ids)
            )
            settings = {**root.config._values, **configuration, **runtime}
            result.provenance = make_provenance(
                isolated,
                "design." + surface,
                isolated._master_zone,
                period_ids=period_ids,
                settings=settings,
            )
            if isolated._results is not None:
                isolated._results.design = result
        view = HeatExchangerNetworkDesignView(
            deepcopy(result),
            utility_names=[
                f"{location.value}.{utility.name}"
                for location, utilities in (
                    (StreamLoc.HotU, self._problem.hot_utilities),
                    (StreamLoc.ColdU, self._problem.cold_utilities),
                )
                for utility in utilities
            ],
            period_weights=self._period_weights(),
            default_utilities=default_utilities_beside_given(isolated._master_zone),
            **self._emission_inputs(costing),
        )
        commit_problem(self._problem, isolated)
        return view

    def _emission_inputs(self, costing=None) -> dict:
        """What a design view needs for its emissions: each utility's
        accounted emission factor in each period, by its network name, the
        electricity factor and the operating hours, at ``costing`` (the
        design call's own; the problem's when ``None``)."""
        from ....analysis.targeting.utilities import accounted_emission_factor
        from ....domain.enums import StreamLoc

        if costing is None:
            costing = self._problem._require_prepared_root_zone().config.costing
        periods = range(max(1, len(self._problem.period_ids)))
        return {
            "emission_factors": {
                f"{location.value}.{utility.name}": tuple(
                    accounted_emission_factor(utility, n) for n in periods
                )
                for location, utilities in (
                    (StreamLoc.HotU, self._problem.hot_utilities),
                    (StreamLoc.ColdU, self._problem.cold_utilities),
                )
                for utility in utilities
            },
            "electricity_emission_factor": costing.ele_emission_factor,
            "annual_op_time": costing.annual_op_time,
        }

    def _period_weights(self) -> dict[str, float]:
        """Each period's share of the year, by period id, as the zone
        resolved them (one weight given for every period holds for each)."""
        root = self._problem._require_prepared_root_zone()
        return {
            period: float(root.weights[index])
            for period, index in self._problem.period_ids.items()
        }

    def network_record(self) -> HeatExchangerNetworkRecord:
        """A new, empty record of one synthesis run's networks.

        Pass it to :meth:`heat_exchanger_network` as ``record`` and poll it
        from another thread while the design runs. A record collects one call.
        """
        from ....analysis.heat_exchanger_networks.results.record import (
            HeatExchangerNetworkRecord,
        )

        return HeatExchangerNetworkRecord()

    def heat_exchanger_network(
        self,
        *,
        zone: "str | Zone | None" = None,
        width: int | None = None,
        depth: int | None = None,
        options: Mapping[str, Any] | None = None,
        period_id: str | None = None,
        design_basis: str | None = None,
        basis_clusters: int | None = None,
        overdesign_percentage=None,
        dt_cont_multipliers=None,
        derivative_thresholds=None,
        stages=None,
        pack_stages: bool | None = None,
        solver=None,
        max_parallel=None,
        best_solutions=None,
        solve_tolerance=None,
        record=None,
        heat_pump=None,
        heat_pump_cost: float = 0.0,
    ) -> HeatExchangerNetworkDesignView:
        """Run HEN synthesis at a search width and depth.

        On a multiperiod case the network serves every operating period;
        ``design_basis`` (``HENS_DESIGN_BASIS``) is what it is synthesised
        from. ``"median"`` (the default) synthesises on a case of each
        stream's period-weighted median over the operating periods, or over
        the heaviest of ``basis_clusters`` clusters of them (weighted
        k-medoids); ``design_basis()`` previews it. ``"period"`` synthesises
        on ``period_id`` alone. Both then fit the network to every period:
        each exchanger gets one area, with bypass where a period needs less,
        and a heater or cooler is added at a stream end where a period needs
        one. ``"all"`` designs over every period at once, after all-period
        targeting when there is none. Passing ``period_id`` implies
        ``"period"``. On a single-period case the basis changes nothing.

        ``overdesign_percentage`` (``HENS_OVERDESIGN_PERCENTAGE``) enlarges
        every heat-recovery area by that margin and rates the network over
        every period at those areas: each period's duties are re-optimised
        for the least utility cost, with bypass where a period needs less.
        ``"optimise"`` picks the margin, up to ``HENS_OVERDESIGN_MAX`` per
        cent, for the least total annual cost. The result's
        ``selected_network.overdesign`` (``NetworkOverdesign``) reports it.

        ``width`` (``HENS_SEARCH_WIDTH``, 0 to 3, default 1) picks the dt_cont
        multipliers: 1.0; 0.75, 1.0 and 1.5; then five and seven values from
        0.5 to 2.0. ``depth`` (``HENS_SEARCH_DEPTH``, 0 to 4, default 1) picks
        the stages and their effort: 0 is the heuristic pinch design method
        alone, 1 adds network evolution, 2 adds the MILP pinch design method
        and the thermal derivative method, and 3 and 4 add more networks and
        wider evolution. An option set explicitly, such as
        ``dt_cont_multipliers`` or ``HENS_HEURISTIC_PDM_NETWORKS``, overrides
        the level.

        Each multiplier scales every stream's and utility's ΔT contribution as
        a zone dt_cont multiplier does in targeting, so 1.0 designs at the
        targeting contributions. The pinch design step keeps those
        contributions; the later thermal derivative and evolution steps choose
        each exchanger's approach by total annual cost, down to 0.1 K, or down
        to ``HENS_MIN_EXCHANGER_APPROACH_SHARE`` (in ``options``) times twice
        the scaled ``THERMAL_DT_CONT`` if that is larger.

        ``record``, from :meth:`network_record`, receives every network
        as soon as it is verified and costed in its final form (fitted to
        every period and rated at the margin where the design calls for it),
        so another thread can poll it while the design runs. The result ranks
        exactly the record's networks. A record collects one call.

        ``zone`` is one zone, by name or address as targeting takes it
        (``"Hospital[S]"``) or as a ``Zone`` such as
        ``problem.master_zone.subzones["Hospital[S]"]``; the network then
        serves that zone's streams alone, with every utility of the problem.
        It is designed on a case derived from the zone, so the problem's
        stored results are not changed. The root zone (the default) designs
        on every stream.

        ``heat_pump`` designs with a heat pump as well as without. It is a
        cycle name (``"carnot"``) or a mapping with ``cycle`` and any of
        ``duty``, ``load``, ``levels``, ``cycle_options``, ``search`` and
        ``options`` as ``target.heat_pump_and_refrigeration`` takes them
        (``duty`` "refrigeration" designs with a refrigerator on the
        process, its condenser free to reject to cold utility or to air,
        and not with ``placement`` "utility"). An ``HPR_*`` or
        ``COSTING_*`` key in its ``options`` wins over the same key in this
        call's ``options``, and that one over the problem's. At each
        dt_cont multiplier the heat pump is targeted with every
        contribution at that multiplier, its condenser and evaporator join
        the case as streams (``problem.with_heat_pump_streams``) and a
        network is designed around them. Each such network records the
        machine (``network.heat_pumps``) and counts its electricity
        (``COSTING_HPR_ELE_PRICE`` over ``COSTING_ANNUAL_OP_TIME``) and
        its compressor, at ``heat_pump_cost`` $ per kW of condenser
        capacity, annualised, in its total annual cost. The result ranks
        them with the networks designed without a heat pump, so the
        selected network says whether the heat pump pays, and at what
        size: without a ``load`` every load fraction at a kink of the net
        load profile (``target.hpr_load_kinks``), and the full load, is
        designed at each multiplier, and
        ``NetworkHeatPump.asked_load_fraction`` names each network's
        (``load_fraction`` the share its machine achieved); with one, that
        size alone. A multiplier and
        size with no heat pump target, or no network around its streams,
        is left out with a warning, as is a network that puts more than
        ``HENS_HEAT_PUMP_STREAM_EXCHANGERS`` exchangers (2 by default) on
        one heat pump stream. The problem's stored design is the one
        without a heat pump. ``record`` is not available with it. On a
        problem with several periods the heat pump is solved as one
        machine over all of them (a shared design), its streams vary by
        period, its electricity is weighted by the period weights and its
        compressor sized on its largest condenser duty; the sizes tried
        are the load kinks of every period.

        With ``HENS_HEAT_PUMP_FREE`` on (the default; set it ``False`` in
        ``options`` to keep the target's streams), a machine with one
        condenser and one evaporator on the process, running in every
        period of the case, is then freed on the topology network evolution
        adopted: its temperatures move up to
        ``HENS_HEAT_PUMP_TEMPERATURE_RANGE`` and its size up to
        ``HENS_HEAT_PUMP_SIZE_RANGE`` a pass, each step checked on the
        actual cycle with the streams fixed there and kept only when the
        network then costs less, for at most ``HENS_HEAT_PUMP_PASSES``
        passes, and a machine shrunk under a twentieth of its starting size
        is dropped. The network ranked holds the machine where it stopped.
        A machine it cannot free keeps the target's streams, with a warning
        when ``HENS_HEAT_PUMP_FREE`` is set in ``options``.
        """
        if heat_pump is not None:
            if record is not None:
                raise ValueError(
                    "record= is not available with heat_pump=: a record collects "
                    "one synthesis run, and a design with a heat pump is several."
                )
            from ....analysis.heat_exchanger_networks.execution.search import (
                resolve_search,
            )
            from ...workflows.heat_pump_design import design_with_heat_pump

            arguments = dict(
                width=width,
                depth=depth,
                options=options,
                period_id=period_id,
                design_basis=design_basis,
                basis_clusters=basis_clusters,
                overdesign_percentage=overdesign_percentage,
                dt_cont_multipliers=dt_cont_multipliers,
                derivative_thresholds=derivative_thresholds,
                stages=stages,
                pack_stages=pack_stages,
                solver=solver,
                max_parallel=max_parallel,
                best_solutions=best_solutions,
                solve_tolerance=solve_tolerance,
            )
            problem = self._problem
            if zone is not None:
                target = problem._resolve_target_zone(zone)
                if target.address != problem._require_prepared_root_zone().address:
                    from ...workflows.case_derivation import _zone_case, zone_options

                    # The zone's own case: its heat pump is targeted there.
                    case = _zone_case(problem, target)
                    arguments["options"] = zone_options(problem, case, options)
                    return case.design.heat_exchanger_network(
                        heat_pump=heat_pump, heat_pump_cost=heat_pump_cost, **arguments
                    )
            _runtime, configuration = self._arguments(
                options=options,
                period_id=period_id,
                width=width,
                depth=depth,
                dt_cont_multipliers=dt_cont_multipliers,
            )
            hens = self._effective_hens(configuration)
            search = resolve_search(hens)
            with inner_design_runs():
                view = design_with_heat_pump(
                    problem,
                    heat_pump,
                    cost_per_kw=heat_pump_cost,
                    max_exchangers=hens.heat_pump_stream_exchangers,
                    multipliers=search.dt_cont_multipliers,
                    arguments=arguments,
                )
            warn_of_a_utility_in_segments(problem, view, hens.forbidden_matches)
            return warned_of_default_utilities(view)
        if zone is not None:
            target = self._problem._resolve_target_zone(zone)
            if target.address != self._problem._require_prepared_root_zone().address:
                from ...workflows.case_derivation import _zone_case, zone_options

                case = _zone_case(self._problem, target)
                return case.design.heat_exchanger_network(
                    width=width,
                    depth=depth,
                    options=zone_options(self._problem, case, options),
                    period_id=period_id,
                    design_basis=design_basis,
                    basis_clusters=basis_clusters,
                    overdesign_percentage=overdesign_percentage,
                    dt_cont_multipliers=dt_cont_multipliers,
                    derivative_thresholds=derivative_thresholds,
                    stages=stages,
                    pack_stages=pack_stages,
                    solver=solver,
                    max_parallel=max_parallel,
                    best_solutions=best_solutions,
                    solve_tolerance=solve_tolerance,
                    record=record,
                )
        from ....analysis.heat_exchanger_networks.utility_only import is_one_sided

        _warn_of_pooling(self._problem, "heat_exchanger_network")
        hens = self._effective_hens(options)
        margin = self._overdesign_margin(overdesign_percentage, hens)
        basis = self._design_basis(design_basis, period_id, hens)
        if is_one_sided(self._problem._require_prepared_root_zone()):
            # Utility exchangers alone need no fit: design over every period.
            if margin is not None:
                raise ValueError(
                    "overdesign is not available for a network of only hot or "
                    "only cold streams."
                )
            basis, period_id = "all", None
        arguments = dict(
            width=width,
            depth=depth,
            options=options,
            dt_cont_multipliers=dt_cont_multipliers,
            derivative_thresholds=derivative_thresholds,
            stages=stages,
            pack_stages=pack_stages,
            solver=solver,
            max_parallel=max_parallel,
            best_solutions=best_solutions,
            solve_tolerance=solve_tolerance,
        )
        if margin is None and basis not in _FITTED_BASES:
            view = self._synthesise(
                basis=basis, period_id=period_id, record=record, **arguments
            )
            warn_of_a_utility_in_segments(self._problem, view, hens.forbidden_matches)
            return warned_of_default_utilities(view)
        with inner_design_runs():
            view = self._design_finalised(
                record,
                basis=basis,
                margin=margin,
                hens=hens,
                period_id=period_id,
                basis_clusters=basis_clusters,
                arguments=arguments,
            )
        warn_of_a_utility_in_segments(self._problem, view, hens.forbidden_matches)
        return warned_of_default_utilities(view)

    def _synthesise(
        self,
        *,
        basis,
        period_id,
        width,
        depth,
        options,
        dt_cont_multipliers,
        derivative_thresholds,
        stages,
        pack_stages,
        solver,
        max_parallel,
        best_solutions,
        solve_tolerance,
        record=None,
    ) -> HeatExchangerNetworkDesignView:
        """Synthesise on this problem: one period, or over every period."""
        from ....analysis.heat_exchanger_networks.service import (
            heat_exchanger_network_open_hens_method_service,
        )

        if basis == "all" and not self._problem.period_results:
            single_run = self._problem._results is not None
            self._problem.target.all_periods.all_heat_integration()
            if single_run:
                # This run is the design's own: the user's stays on show.
                self._problem._last_run_all_periods = False
        runtime, configuration = self._arguments(
            options=options,
            period_id=period_id,
            width=width,
            depth=depth,
            dt_cont_multipliers=dt_cont_multipliers,
            derivative_thresholds=derivative_thresholds,
            stages=stages,
            pack_stages=pack_stages,
            solver=solver,
            max_parallel=max_parallel,
            best_solutions=best_solutions,
            solve_tolerance=solve_tolerance,
        )
        return self._run(
            heat_exchanger_network_open_hens_method_service,
            surface="heat_exchanger_network",
            runtime=runtime,
            configuration=configuration,
            workspace_variant=None,
            record=record,
        )

    def pinch_design(
        self, *, options=None, period_id=None, **kwargs
    ) -> HeatExchangerNetworkDesignView:
        """Run the pinch design method only.

        The heuristic (Linnhoff rules) method makes up to
        ``HENS_HEURISTIC_PDM_NETWORKS`` networks per dt_cont multiplier. The
        MILP method adds its networks from search depth 2 or with
        ``HENS_PDM_MILP``, and runs in the heuristic's place at any multiplier
        where the heuristic realises no network.
        """
        from ....analysis.heat_exchanger_networks.service import (
            heat_exchanger_network_pinch_design_method_service,
        )

        runtime, configuration = self._arguments(
            options=options, period_id=period_id, step="pinch_design", **kwargs
        )
        # The call's period, as an argument or in its options.
        self._refuse_period_scope(runtime.get("period_id"), "pinch_design")
        _warn_of_pooling(self._problem, "pinch_design")
        return warned_of_default_utilities(
            self._run(
                heat_exchanger_network_pinch_design_method_service,
                surface="pinch_design",
                runtime=runtime,
                configuration=configuration,
                workspace_variant=None,
            )
        )

    def thermal_derivative(
        self,
        initial_networks=None,
        *,
        options=None,
        period_id=None,
        **kwargs,
    ) -> HeatExchangerNetworkDesignView:
        """Run seeded thermal derivative synthesis only.

        The step minimises hot utility (the utilities' cost where a side has
        a choice of utility), not total annual cost, so its seeds are ranked
        alongside its networks and it returns none dearer than they are.
        Follow it with ``network_evolution``, which searches for cheaper
        networks by total annual cost, as the full workflow does.
        """
        from ....analysis.heat_exchanger_networks.service import (
            heat_exchanger_network_thermal_derivative_method_service,
        )

        runtime, configuration = self._arguments(
            options=options, period_id=period_id, step="thermal_derivative", **kwargs
        )
        # The call's period, as an argument or in its options.
        self._refuse_period_scope(runtime.get("period_id"), "thermal_derivative")
        _warn_of_pooling(self._problem, "thermal_derivative")
        return warned_of_default_utilities(
            self._run(
                heat_exchanger_network_thermal_derivative_method_service,
                surface="thermal_derivative",
                runtime=runtime,
                configuration=configuration,
                initial_networks=initial_networks,
                workspace_variant=None,
            )
        )

    def network_evolution(
        self,
        initial_networks=None,
        *,
        options=None,
        period_id=None,
        **kwargs,
    ) -> HeatExchangerNetworkDesignView:
        """Run seeded network evolution synthesis only."""
        from ....analysis.heat_exchanger_networks.service import (
            heat_exchanger_network_evolution_method_service,
        )

        runtime, configuration = self._arguments(
            options=options, period_id=period_id, step="network_evolution", **kwargs
        )
        # The call's period, as an argument or in its options.
        self._refuse_period_scope(runtime.get("period_id"), "network_evolution")
        # A site seed records its processes (``site_processes``) and is
        # evolved within each; a site network does not, and is pooled. One
        # network, or the JSON of one, is a seed as a sequence's item is.
        from ....domain.heat_exchanger_network import HeatExchangerNetwork

        if isinstance(initial_networks, HeatExchangerNetwork | Mapping):
            seeds = (initial_networks,)
        else:
            seeds = tuple(initial_networks or ())

        def metadata(seed) -> Mapping:
            found = (
                seed.get("source_metadata")
                if isinstance(seed, Mapping)
                else getattr(seed, "source_metadata", None)
            )
            return found or {}

        pooled = not seeds or any(
            not metadata(seed).get("site_processes") for seed in seeds
        )
        if pooled:
            _warn_of_pooling(self._problem, "network_evolution")
        return warned_of_default_utilities(
            self._run(
                heat_exchanger_network_evolution_method_service,
                surface="network_evolution",
                runtime=runtime,
                configuration=configuration,
                initial_networks=initial_networks,
                workspace_variant=None,
            )
        )

    _STRUCTURE_KEYS = frozenset(
        {"recovery", "heaters", "coolers", "hot_utility", "cold_utility", "stage_count"}
    )


class _DesignAccessorDescriptor:
    """Non-data descriptor exposing design workflows on problem instances."""

    @overload
    def __get__(
        self, obj: None, owner: type | None = None
    ) -> _DesignAccessorDescriptor: ...
    @overload
    def __get__(
        self, obj: PinchProblem, owner: type | None = None
    ) -> DesignAccessor: ...
    def __get__(
        self, obj: PinchProblem | None, owner: type | None = None
    ) -> DesignAccessor | _DesignAccessorDescriptor:
        if obj is None:
            return self
        return DesignAccessor(obj)
