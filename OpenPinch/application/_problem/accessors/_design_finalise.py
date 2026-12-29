"""Finalising a designed network. The DesignAccessor methods that hold a
network to the approach it was designed at, fit it to every period, and
overdesign it, with the keys that cache each result.
"""

from __future__ import annotations

import json
import threading
import warnings
from copy import copy
from typing import TYPE_CHECKING, Any, Mapping

from ....domain.enums import HeatExchangerNetworkDesignMethod
from ..arguments import (
    split_runtime_and_configuration_options,
    temporary_zone_configuration,
)
from ..output.design_view import HeatExchangerNetworkDesignView
from ._design_common import (
    _FITTED_BASES,
    _records_no_rule,
    _with_released_levels,
)

if TYPE_CHECKING:
    pass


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
    the level targets the network records and, with them, whether it meets
    them (the fit holds them only then, or under
    ``HENS_EVOLUTION_LEVEL_HOLDS`` ``"fixed"``) and its dt_cont multiplier,
    at which the fit may target them again (``_period_level_targets``).
    Networks that share all of it have one fit.
    """
    from ....analysis.heat_exchanger_networks.reporting.ranking import (
        holds_utility_levels,
    )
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
            "meets_levels": holds_utility_levels(network),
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


class _FinaliseDesign:
    """DesignAccessor's design rule, finalise, fit and overdesign methods."""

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
        dropped: list[Any] = []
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
                        dropped.append(outcome.network)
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
            # One period has no fit: its networks are only rated.
            done_to = "fitted to every period and rated" if fit else "rated"
            if not ranked:
                cause = f" ({failures[-1]})" if failures else ""
                raise WorkflowContractError(
                    f"no synthesised heat exchanger network could be {done_to}{cause}."
                ) from (failures[-1] if failures else None)
            if failures:
                count = len(failures)
                lost = min(dropped, key=lambda one: one.total_annual_cost or 0.0)
                warnings.warn(
                    f"{count} synthesised network{'s' if count > 1 else ''} "
                    f"could not be {done_to}, and "
                    f"{'were' if count > 1 else 'was'} dropped ({failures[0]}): "
                    f"{'the cheapest is ' if count > 1 else ''}"
                    f"network {lost.task_id!r} of {len(lost.exchangers)} "
                    f"exchangers, {lost.total_annual_cost or 0.0:,.0f} $/y as "
                    "synthesised; the selected network is the cheapest of the rest.",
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
