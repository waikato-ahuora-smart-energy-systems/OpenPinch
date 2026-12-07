"""Descriptive heat-exchanger-network design workflows."""

from __future__ import annotations

import json
import threading
import warnings
from copy import copy, deepcopy
from typing import TYPE_CHECKING, Any, Mapping, overload

from ..arguments import (
    split_runtime_and_configuration_options,
    temporary_zone_configuration,
)
from ..output.design_view import HeatExchangerNetworkDesignView
from ._design_basis import _BasisDesign
from ._design_common import (
    _records_no_rule,
    _with_released_levels,
)
from ._design_duties import _DutyDesign
from ._design_retrofit import _RetrofitDesign
from ._design_site import _SiteDesign

if TYPE_CHECKING:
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
# Design bases synthesised on a derived case, whose networks are then fitted
# to every period.
_FITTED_BASES = ("median", "period")
# The smallest dt_cont multiplier a fit is asked for. With a share of 0 every
# contribution scales to nothing and each pair is held to its 0.1 K floor;
# the arrays need a positive multiplier to say so.
_LEAST_MULTIPLIER = 1e-6


def _rounded(value):
    if isinstance(value, float):
        return float(f"{value:.9g}")
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return value


def _finalise_key(network, approach=None) -> str:
    """What fitting and rating ``network`` depend on, as a lookup key.

    The task labels (``task_id`` and the ``dt_cont_multiplier`` summary
    metric) are left out; in their place is ``approach``, the design
    approach fit and rating keep (``_design_approach``), which the
    multiplier sets for a pinch design network only. The level targets stay
    in: the fit holds them. Values are
    rounded to 9 significant digits, since solves of one network in
    different tasks agree to about 1e-15 relative, not bit for bit.
    """
    data = network.model_dump(mode="json")
    data.pop("task_id", None)
    data.get("summary_metrics", {}).pop("dt_cont_multiplier", None)
    data["design_approach"] = approach
    data["utility_level_targets"] = (network.source_metadata or {}).get(
        "utility_level_targets"
    )
    return json.dumps(_rounded(data), sort_keys=True)


def _fit_key(network, approach=None) -> str:
    """What fitting ``network`` to every period depends on, as a lookup key.

    The fit sets every duty and area afresh, so of the network it reads only
    the structure: each exchanger's kind, streams and stage, the slice of
    its utility a heater or cooler draws on (named in its id,
    ``slice_label``; the fit holds that slice's temperatures), and the
    stage count (``period_fit.py``). An exchanger idle in the basis case
    counts, as it may carry duty in another period. With these go
    ``approach``, the design approach the fit holds (``_design_approach``),
    the level targets it holds and, for a network that holds levels, its
    dt_cont multiplier, at which the fit may target them again
    (``_period_level_targets``). Networks that share all of it have one fit.
    """
    from ....analysis.heat_exchanger_networks.solver.utility_slices import (
        slice_label,
    )

    exchangers = sorted(
        (
            exchanger.kind.value,
            str(exchanger.source_stream),
            str(exchanger.sink_stream),
            repr(exchanger.stage),
            slice_label(exchanger) or "",
        )
        for exchanger in network.exchangers
    )
    levels = (network.source_metadata or {}).get("utility_level_targets")
    return json.dumps(
        {
            "exchangers": exchangers,
            "stage_count": network.stage_count,
            "design_approach": approach,
            "utility_level_targets": levels,
            # Held levels that do not cover every period are targeted again
            # at the network's own multiplier (``_period_level_targets``).
            "level_multiplier": (
                (network.summary_metrics or {}).get("dt_cont_multiplier", 1.0)
                if levels
                else None
            ),
        },
        sort_keys=True,
        default=repr,
    )


def _set_if_supplied(values: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        values[key] = value


class DesignAccessor(_RetrofitDesign, _DutyDesign, _BasisDesign, _SiteDesign):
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
    ) -> tuple[dict[str, Any], dict[str, Any]]:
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
        from ....domain.enums import StreamLoc
        from ..targeting.execution import walk_zone_tree
        from ..targeting.provenance import make_provenance
        from ..targeting.state import commit_problem, snapshot_problem

        isolated = snapshot_problem(self._problem)
        root = isolated._build_execution_master_zone()
        stored_configs = {zone.address: zone.config for zone in walk_zone_tree(root)}
        with temporary_zone_configuration(root, configuration):
            result = service(isolated, options=runtime, **service_kwargs)
        # A specialized service may prepare thermal targets transactionally and
        # replace the tree. Restore stored configuration on the committed tree too.
        for zone in walk_zone_tree(isolated._master_zone):
            zone.config = stored_configs[zone.address]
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
        )
        commit_problem(self._problem, isolated)
        return view

    def _period_weights(self) -> dict[str, float]:
        """Each period's share of the year, by period id, as the zone
        resolved them (one weight given for every period holds for each)."""
        root = self._problem._require_prepared_root_zone()
        return {
            period: float(root.weights[index])
            for period, index in self._problem.period_ids.items()
        }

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

        ``record``, a ``HeatExchangerNetworkRecord``, receives every network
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
        ``load``, ``levels``, ``cycle_options``, ``search`` and ``options``
        as ``target.heat_pump_and_refrigeration`` takes them. At each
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
        designed at each multiplier, and ``NetworkHeatPump.load_fraction``
        names each network's; with one, that size alone. A multiplier and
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
                    from ...workflows.case_derivation import _zone_case

                    # The zone's own case: its heat pump is targeted there.
                    return _zone_case(problem, target).design.heat_exchanger_network(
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
            root = problem._require_prepared_root_zone()
            with temporary_zone_configuration(root, configuration):
                # The prices and annualisation this call costs its networks
                # with, for the heat pump's electricity and compressor.
                costing = copy(root.config.costing)
            return design_with_heat_pump(
                problem,
                heat_pump,
                cost_per_kw=heat_pump_cost,
                costing=costing,
                max_exchangers=hens.heat_pump_stream_exchangers,
                multipliers=search.dt_cont_multipliers,
                arguments=arguments,
            )
        if zone is not None:
            target = self._problem._resolve_target_zone(zone)
            if target.address != self._problem._require_prepared_root_zone().address:
                from ...workflows.case_derivation import _zone_case

                return _zone_case(self._problem, target).design.heat_exchanger_network(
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
                    record=record,
                )
        from ....analysis.heat_exchanger_networks.utility_only import is_one_sided

        if len(self._process_zones()) > 1:
            warnings.warn(
                "heat_exchanger_network() pools the streams of every process "
                "zone, so it allows any inter-process match with no piping "
                "cost and places utilities by temperature for the site. Use "
                "design.total_site_heat_exchanger_network() for a network that "
                "recovers heat within each process and pays only for the "
                "site's net utility use.",
                UserWarning,
                stacklevel=2,
            )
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
            return self._synthesise(
                basis=basis, period_id=period_id, record=record, **arguments
            )
        return self._design_finalised(
            record,
            basis=basis,
            margin=margin,
            hens=hens,
            period_id=period_id,
            basis_clusters=basis_clusters,
            arguments=arguments,
        )

    def _design_approach(self, network, hens) -> dict[str, Any]:
        """The minimum approach ``network``'s method designed it to, as
        duty optimisation arguments. A network that records no design rule
        (no method, no solved approach, no multiplier: one written by hand)
        is held to the 0.1 K guard, so its areas decide.

        Every network keeps each stream's own contribution, as synthesis
        does: a pinch design (or a network of unknown method) scaled by its
        dt_cont multiplier, a thermal derivative or evolution network by
        that multiplier times ``hens``'s ``min_exchanger_approach_share``.
        The fixed-structure model floors each pair at 0.1 K. A network that
        records the minimum approach it was solved at (its
        ``approach_temperature`` summary metric) keeps that instead, on
        every exchanger: ``exchanger_approach_temperatures`` given to that
        solve are not recorded.
        """
        from ....analysis.heat_exchanger_networks.duty_optimisation import (
            DEFAULT_FEASIBILITY_APPROACH,
        )
        from ....domain.enums import HeatExchangerNetworkDesignMethod

        # A network solved at a given minimum approach records it. It does
        # not record that solve's per-exchanger approaches, which no later
        # solve has read: they are given again where they are wanted.
        floor = (network.summary_metrics or {}).get("approach_temperature")
        if floor is not None:
            return {"min_approach_temperature": float(floor)}
        recorded_multiplier = (network.summary_metrics or {}).get(
            "dt_cont_multiplier"
        ) or (network.source_metadata or {}).get("dt_cont_multiplier")
        if _records_no_rule(network):
            # A network that records no design rule (written by hand) is
            # limited by its installed areas, with only the guard to keep
            # each end apart (review finding 43).
            return {"min_approach_temperature": DEFAULT_FEASIBILITY_APPROACH}
        multiplier = float(recorded_multiplier or 1.0)
        if network.method in {
            "TDM",
            "ESM",
            HeatExchangerNetworkDesignMethod.ThermalDerivative.value,
            HeatExchangerNetworkDesignMethod.NetworkEvolution.value,
        }:
            # Each pair's contributions at multiplier x share, floored on the
            # pair at 0.1 K, as the step that designed the network held them.
            # The share the network records it was designed with; one that
            # records none takes the configuration's.
            recorded = (network.source_metadata or {}).get(
                "min_exchanger_approach_share",
                (network.summary_metrics or {}).get("min_exchanger_approach_share"),
            )
            share = float(
                hens.min_exchanger_approach_share if recorded is None else recorded
            )
            return {
                "problem_approach": True,
                "dt_cont_multiplier": max(multiplier * share, _LEAST_MULTIPLIER),
            }
        return {"problem_approach": True, "dt_cont_multiplier": multiplier}

    def _effective_hens(self, options):
        """The HENS configuration a call runs with: its options over the stored."""
        from copy import copy

        if options is not None and not isinstance(options, Mapping):
            raise TypeError("design options must be supplied as a mapping.")
        _runtime, configuration = split_runtime_and_configuration_options(options)
        root = self._problem._require_prepared_root_zone()
        with temporary_zone_configuration(root, configuration):
            return copy(root.config.hens)

    def _design_finalised(
        self, record, *, basis, margin, hens, period_id, basis_clusters, arguments
    ) -> HeatExchangerNetworkDesignView:
        """Synthesise, admitting each network once fitted and rated.

        On a derived basis every network is fitted to every period; with a
        margin it is then rated at it. The fitted, rated networks make up
        ``record`` and the result, whose first is selected.
        """
        from ....analysis.heat_exchanger_networks.errors import WorkflowContractError
        from ....analysis.heat_exchanger_networks.results.record import (
            HeatExchangerNetworkRecord,
            running,
        )
        from ....analysis.heat_exchanger_networks.results.selection import (
            select_network,
        )
        from ....analysis.heat_exchanger_networks.solver.dependencies import (
            MissingSynthesisDependencyError,
            MissingSynthesisSolverError,
        )

        record = HeatExchangerNetworkRecord() if record is None else record
        fit = basis in _FITTED_BASES
        call = {key: arguments[key] for key in ("options", "solver", "solve_tolerance")}
        # What the networks admitted now were synthesised from; a derived
        # basis replaces it for each case it synthesises.
        source: dict[str, Any] = {"current": {}}
        finalised: dict[int, tuple] = {}
        failures: list[Exception] = []
        # Each distinct network is fitted and rated once: searches offer the
        # same network again from other tasks. ``None`` marks a failed one.
        finished: dict[str, tuple | None] = {}
        # Pooled runs offer networks from a hand-off thread and the calling
        # thread at once; one finalises at a time so each key is done once.
        finishing = threading.Lock()

        def finalise(outcome):
            approach = self._design_approach(outcome.network, hens)
            # A fit sets duties and areas afresh, so networks of one
            # structure share it; a rating alone keeps each network's areas.
            key = (
                _fit_key(outcome.network, approach)
                if fit
                else _finalise_key(outcome.network, approach)
            )
            with finishing:
                if key not in finished:
                    try:
                        finished[key] = self._finalise_network(
                            outcome.network, fit=fit, margin=margin, hens=hens, **call
                        )
                    except (
                        MissingSynthesisDependencyError,
                        MissingSynthesisSolverError,
                    ):
                        raise
                    except (ValueError, RuntimeError) as exc:
                        failures.append(exc)
                        finished[key] = None
                done = finished[key]
            if done is None:
                return None
            view, fitted = done
            # The fit and rating are fixed-structure solves, run as network
            # evolution tasks; the network stays the design of the method
            # that made it, at the multiplier and approach share it was
            # designed with, which a later rating reads (_design_approach).
            designed = outcome.network
            recorded = designed.source_metadata or {}
            metadata = dict(view.selected_network.source_metadata or {})
            multiplier = (designed.summary_metrics or {}).get(
                "dt_cont_multiplier"
            ) or recorded.get("dt_cont_multiplier")
            # Both also go in the summary metrics, which a network's JSON
            # keeps; source_metadata is left out of it.
            metrics = dict(view.selected_network.summary_metrics or {})
            if multiplier is not None:
                metadata["dt_cont_multiplier"] = float(multiplier)
                metrics["dt_cont_multiplier"] = float(multiplier)
            else:
                metadata.pop("dt_cont_multiplier", None)
                metrics.pop("dt_cont_multiplier", None)
            if recorded.get("min_exchanger_approach_share") is not None:
                share = recorded["min_exchanger_approach_share"]
                metadata["min_exchanger_approach_share"] = share
                metrics["min_exchanger_approach_share"] = share
            else:
                # The fit records the share it held (1, at the design's
                # multiplier times its share); the design's own is read again.
                metadata.pop("min_exchanger_approach_share", None)
                metrics.pop("min_exchanger_approach_share", None)
            network = view.selected_network.model_copy(
                update={
                    "method": designed.method,
                    "source_metadata": metadata,
                    "summary_metrics": metrics,
                }
            )
            final = outcome.model_copy(
                update={
                    "network": network,
                    "objective_value": network.total_annual_cost,
                }
            )
            finalised[id(final)] = (final, view, fitted, source["current"])
            return final

        with running(record, finalise=finalise):
            if basis == "period":
                self._design_on_basis_period(period_id, source=source, **arguments)
            elif basis == "median":
                self._design_on_median_basis(
                    basis_clusters, hens, source=source, **arguments
                )
            else:
                synthesis = self._synthesise(
                    basis=basis, period_id=period_id, **arguments
                )
                source["current"]["synthesis"] = synthesis
            ranked = record.outcomes()
            if not ranked:
                raise WorkflowContractError(
                    "no synthesised heat exchanger network could be fitted to "
                    "every period and rated."
                ) from (failures[-1] if failures else None)
            if failures:
                count = len(failures)
                warnings.warn(
                    f"{count} synthesised network{'s' if count > 1 else ''} "
                    "could not be fitted to every period and rated, and "
                    f"{'were' if count > 1 else 'was'} dropped ({failures[0]}); "
                    "the selected network is the cheapest of the rest.",
                    UserWarning,
                    stacklevel=4,
                )
            _final, view, fitted, origin = finalised[id(ranked[0])]
            view.result.provenance = self._finalised_provenance(
                view, fitted, origin, margin=margin
            )
            # The search the call asked for, not the fit's or rating's.
            view.result.manifest = origin["synthesis"].result.manifest
            view.result.ranked_networks = ranked
            select_network(view.result)
            self._problem._results.design = view.result
        return view

    def _finalise_network(
        self, network, *, fit, margin, hens, options, solver, solve_tolerance
    ):
        """``network`` in its final form: fitted to every period, then rated.

        The one fit and rating path: every network a fitted or overdesigned
        design admits goes through it. The rating holds the approach the fit
        held: the design's, or the fallback's after a fit that warned.
        Returns the final view and the fit's view (``None`` without a fit).
        """
        view = fitted = None
        # Read before the fit: its result is labelled a duty optimisation.
        approach = self._design_approach(network, hens)
        if fit:
            view = fitted = self._fit_to_all_periods(
                network,
                options=options,
                solver=solver,
                solve_tolerance=solve_tolerance,
            )
            network = view.selected_network
            # A fit at a floor (the design's, or the fallback's when the
            # design approach could not be kept) sized the areas for it: the
            # rating holds the same floor.
            floor = (network.summary_metrics or {}).get("approach_temperature")
            if floor is not None:
                approach = {"min_approach_temperature": float(floor)}
        if margin is not None:
            view = self._overdesigned(
                network,
                margin,
                hens=hens,
                options=options,
                solver=solver,
                solve_tolerance=solve_tolerance,
                approach=approach,
            )
        return view, fitted

    def _finalised_provenance(self, view, fitted, origin, *, margin):
        """The final view's provenance: the synthesis settings it came from."""
        from ..targeting.provenance import canonical_json

        synthesis = origin["synthesis"].result.provenance
        if fitted is not None:
            fitted = fitted.result.provenance
            settings = (
                dict(fitted.effective_settings)
                | dict(synthesis.effective_settings)
                | origin["basis_settings"]
            )
            synthesis = fitted.model_copy(
                update={
                    "method_id": "design.heat_exchanger_network",
                    "period_ids": tuple(self._problem.period_ids),
                    "effective_settings_json": canonical_json(settings),
                }
            )
        if margin is None:
            return synthesis
        settings = dict(synthesis.effective_settings) | {
            "HENS_OVERDESIGN_PERCENTAGE": margin
        }
        return view.result.provenance.model_copy(
            update={
                "method_id": synthesis.method_id,
                "effective_settings_json": canonical_json(settings),
            }
        )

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
            self._problem.target.all_periods.all_heat_integration()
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

    def _overdesign_margin(self, overdesign_percentage, hens):
        from ....analysis.heat_exchanger_networks.overdesign import validate_margin

        if overdesign_percentage is None:
            overdesign_percentage = hens.overdesign_percentage
        return validate_margin(overdesign_percentage)

    def _apply_overdesign(
        self,
        network,
        margin,
        *,
        basis=None,
        hens=None,
        options=None,
        solver=None,
        solve_tolerance=None,
    ):
        """Rate ``network`` with its recovery areas enlarged by ``margin``.

        The rating solves run with the call's ``options``, ``solver`` and
        ``solve_tolerance``; ``hens`` (default: the stored configuration)
        gives the margin limit.
        """
        from ....analysis.heat_exchanger_networks.overdesign import validate_margin
        from ..targeting.provenance import canonical_json

        margin = validate_margin(margin)
        if hens is None:
            hens = self._effective_hens(options)
        view = self._overdesigned(
            network,
            margin,
            hens=hens,
            options=options,
            solver=solver,
            solve_tolerance=solve_tolerance,
        )
        settings = dict((basis or view).result.provenance.effective_settings) | {
            "HENS_OVERDESIGN_PERCENTAGE": margin
        }
        provenance = view.result.provenance.model_copy(
            update={
                "method_id": (basis or view).result.provenance.method_id,
                "effective_settings_json": canonical_json(settings),
            }
        )
        view.result.provenance = provenance
        self._problem._results.design = view.result
        return view

    def _overdesigned(
        self, network, margin, *, hens, options, solver, solve_tolerance, approach=None
    ):
        """The rating of ``network`` at ``margin``, its metrics on the network.

        ``approach`` is the design approach to rate at (``_design_approach``
        of the synthesised network); by default ``network``'s own.
        """
        from ....analysis.heat_exchanger_networks.overdesign import apply_overdesign

        view, metrics = apply_overdesign(
            network,
            margin,
            maximum=float(hens.overdesign_max),
            # At the approach the network was designed to, not the 1 K
            # rating default: evolution designs down to 0.1 K.
            rate=lambda installed: self._optimise_duties(
                installed,
                objective="rating",
                options=options,
                solver=solver,
                solve_tolerance=solve_tolerance,
                **(approach or self._design_approach(network, hens)),
            ),
        )
        view.selected_network.overdesign = metrics
        # Rating does not hold the levels: the rated network keeps the ones
        # its design held, to be checked against.
        return _with_released_levels(
            view,
            (network.source_metadata or {}).get("utility_level_targets"),
            held=False,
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
            options=options, period_id=period_id, **kwargs
        )
        # The call's period, as an argument or in its options.
        self._refuse_period_scope(runtime.get("period_id"), "pinch_design")
        return self._run(
            heat_exchanger_network_pinch_design_method_service,
            surface="pinch_design",
            runtime=runtime,
            configuration=configuration,
            workspace_variant=None,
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
            options=options, period_id=period_id, **kwargs
        )
        # The call's period, as an argument or in its options.
        self._refuse_period_scope(runtime.get("period_id"), "thermal_derivative")
        return self._run(
            heat_exchanger_network_thermal_derivative_method_service,
            surface="thermal_derivative",
            runtime=runtime,
            configuration=configuration,
            initial_networks=initial_networks,
            workspace_variant=None,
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
            options=options, period_id=period_id, **kwargs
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
        if pooled and len(self._process_zones()) > 1:
            warnings.warn(
                "network_evolution() pools the streams of every process zone, "
                "so it allows any inter-process match with no piping cost and "
                "does not hold each process's utility levels, even when it is "
                "given a site network. Use "
                "design.total_site_heat_exchanger_network() to design the site.",
                UserWarning,
                stacklevel=2,
            )
        return self._run(
            heat_exchanger_network_evolution_method_service,
            surface="network_evolution",
            runtime=runtime,
            configuration=configuration,
            initial_networks=initial_networks,
            workspace_variant=None,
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
