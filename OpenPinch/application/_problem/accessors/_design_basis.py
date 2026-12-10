"""Design bases. The DesignAccessor methods that choose the case a network is
synthesised on (one period, a median of a cluster of periods, or a derived
case) before it is fitted to every period.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ....contracts.synthesis.basis import HenDesignBasis


class _BasisDesign:
    """DesignAccessor's design basis methods."""

    def _design_basis(self, design_basis: str | None, period_id: str | None, hens=None):
        """The basis a multiperiod design is synthesised from; None for one period.

        ``hens`` is the call's configuration (default: the stored one).
        """
        from ....domain.configuration_fields import HENS_DESIGN_BASIS_VALUES

        if design_basis is not None and design_basis not in HENS_DESIGN_BASIS_VALUES:
            raise ValueError(
                "design_basis must be one of "
                + ", ".join(repr(value) for value in sorted(HENS_DESIGN_BASIS_VALUES))
                + f"; got {design_basis!r}."
            )
        if design_basis == "all" and period_id is not None:
            raise ValueError(
                "design_basis='all' designs over every period; drop period_id, "
                "or pass design_basis='period' to design on that period."
            )
        if len(self._problem.period_ids) <= 1:
            return None
        if hens is None:
            hens = self._problem._require_prepared_root_zone().config.hens
        basis = design_basis or (
            "period" if period_id is not None else hens.design_basis
        )
        if basis == "period" and period_id is None:
            raise ValueError("design_basis='period' needs a period_id to design on.")
        return basis

    def design_basis(
        self, *, design_basis="median", basis_clusters=None
    ) -> HenDesignBasis:
        """Preview the median design basis without synthesising a network.

        Returns the clusters of operating periods (members, weights, weight
        shares and medoids) and the synthetic stream table of the heaviest
        cluster: each stream's period-weighted medians, and whether it runs
        in enough of the cluster's weight to be in.
        """
        from ....contracts.synthesis.basis import (
            HenBasisCluster,
            HenBasisStream,
            HenDesignBasis,
        )

        if design_basis != "median":
            raise ValueError(
                f"only the 'median' design basis has a preview; got {design_basis!r}."
            )
        basis, clusters = self._median_basis(basis_clusters)
        total = sum(cluster.weight for cluster in basis.clusters)
        return HenDesignBasis(
            design_basis="median",
            basis_clusters=clusters,
            clusters=tuple(
                HenBasisCluster(
                    period_ids=tuple(basis.period_ids[i] for i in cluster.members),
                    weights=cluster.weights,
                    weight_share=cluster.weight / total,
                    medoid=basis.period_ids[cluster.medoid],
                )
                for cluster in basis.clusters
            ),
            basis_cluster=basis.basis_cluster,
            streams=tuple(
                HenBasisStream(
                    name=stream.name,
                    zone=stream.zone,
                    included=stream.included,
                    active_share=stream.active_share,
                    quantities=stream.quantities,
                    units=stream.units,
                )
                for stream in basis.streams[basis.basis_cluster]
            ),
        )

    def _median_basis(self, basis_clusters, hens=None):

        from ....analysis.heat_exchanger_networks.basis.synthetic_case import (
            median_basis,
        )

        if hens is None:
            hens = self._problem._require_prepared_root_zone().config.hens
        clusters = int(
            hens.basis_clusters if basis_clusters is None else basis_clusters
        )
        basis = median_basis(
            self._with_prepared_heat_flows(self._problem.to_problem_json()),
            tuple(self._problem.period_ids),
            tuple(self._problem.master_zone.weights),
            clusters=clusters,
            active_share=float(hens.basis_active_share),
        )
        lone = [
            basis.period_ids[cluster.members[0]]
            for cluster in basis.clusters
            if len(cluster.members) == 1
        ]
        if clusters > 1 and lone:
            warnings.warn(
                "median design basis clusters with one period: "
                + ", ".join(lone)
                + "; their basis is that period alone.",
                RuntimeWarning,
                stacklevel=3,
            )
        # A stream that runs in the year but is not in a basis case the
        # design is made on is left out: the fit can only add a heater or
        # cooler at its end. The designed cases are the dominant cluster's,
        # or every cluster's with HENS_BASIS_CANDIDATES "all"; a stream's
        # share is of the year, each cluster's share by its weight.
        designed = (
            range(len(basis.clusters))
            if hens.basis_candidates == "all"
            else (basis.basis_cluster,)
        )
        year = sum(cluster.weight for cluster in basis.clusters) or 1.0
        runs: dict[tuple[str, str], float] = {}
        for cluster, rows in zip(basis.clusters, basis.streams):
            for row in rows:
                key = (row.zone, row.name)
                runs[key] = (
                    runs.get(key, 0.0) + row.active_share * cluster.weight / year
                )
        left_out = {
            key: runs[key]
            for k in designed
            for row in basis.streams[k]
            if not row.included and runs[(key := (row.zone, row.name))] > 0.0
        }
        if left_out:

            def percent(share: float) -> str:
                return f"{100.0 * share:.0f} %"

            warnings.warn(
                "the median design basis leaves out streams that run under "
                f"{percent(float(hens.basis_active_share))} of the year "
                "(HENS_BASIS_ACTIVE_SHARE): "
                + ", ".join(
                    f"{name} in {zone} (runs {percent(share)} of the year)"
                    for (zone, name), share in left_out.items()
                )
                + ". The design fits them with a heater or cooler at their "
                "end only; design_basis='all' designs them in.",
                UserWarning,
                stacklevel=3,
            )
        return basis, clusters

    def _with_prepared_heat_flows(self, source: dict) -> dict:
        """``source`` with each stream's heat flow given.

        A stream given by its heat capacity flowrate has no ``heat_flow`` in
        the source; the prepared stream's heat flow (per period) is used,
        matched in the stream's own zone by its full ``<zone path>.<name>``.
        """
        zone = self._problem.master_zone
        for record in source.get("streams", []):
            if record.get("heat_flow") is not None:
                continue
            owner = zone.get_subzone(record.get("zone"))
            if owner is None:
                continue
            key = f"{owner.address}.{record.get('name')}"
            matches = [
                stream
                for collection in (owner.hot_streams, owner.cold_streams)
                for k, stream in collection.items()
                if k == key
            ]
            if len(matches) != 1:
                continue
            value = matches[0].heat_flow
            record["heat_flow"] = {
                "values": [abs(float(v)) for v in value.period_values],
                "unit": str(value.unit),
            }
        return source

    def _design_on_median_basis(self, basis_clusters, hens, *, source, **arguments):
        """Synthesise on each candidate cluster's median case.

        Every case's fitted networks join one record, so the cheapest fitted
        network over all of them is selected.
        """
        basis, clusters = self._median_basis(basis_clusters, hens)
        candidates = (
            range(len(basis.clusters))
            if hens.basis_candidates == "all"
            else (basis.basis_cluster,)
        )
        for n in candidates:
            cluster = basis.clusters[n]
            case = type(self._problem)(
                basis.sources[n], project_name=self._problem.project_name
            )
            self._design_on_derived_basis(
                case,
                {
                    "HENS_DESIGN_BASIS": "median",
                    "HENS_BASIS_CLUSTERS": clusters,
                    "basis_period_ids": [basis.period_ids[i] for i in cluster.members],
                    "basis_medoid": basis.period_ids[cluster.medoid],
                },
                source=source,
                **arguments,
            )

    def _design_on_basis_period(self, period_id: str, *, source, **arguments):
        """Synthesise on ``period_id`` alone."""
        from ...workflows.case_derivation import single_period_case

        self._design_on_derived_basis(
            single_period_case(self._problem, period_id),
            {"HENS_DESIGN_BASIS": "period", "basis_period_id": str(period_id)},
            source=source,
            **arguments,
        )

    def _design_on_derived_basis(self, case, basis_settings, *, source, **arguments):
        """Synthesise on a derived single-period ``case``.

        Each network it admits is fitted to every period (and rated) on its
        way into the run's record; ``source`` tells the fit which case and
        settings the network came from, for the provenance.
        """
        origin = {"basis_settings": basis_settings}
        source["current"] = origin
        # The margin is applied once, to the fitted network, never to the
        # basis design.
        basis_options = dict(arguments["options"] or {}) | {
            "HENS_OVERDESIGN_PERCENTAGE": None
        }
        origin["synthesis"] = case.design.heat_exchanger_network(
            **(arguments | {"options": basis_options})
        )

    def _refuse_period_scope(self, period_id, tool: str) -> None:
        """Raise for a ``period_id`` on a multiperiod case: the standalone
        methods design over every period."""
        if period_id is None or len(self._problem.period_ids) <= 1:
            return
        raise ValueError(
            f"{tool} designs over every period; to design on period "
            f"{period_id!r}, use heat_exchanger_network(design_basis='period', "
            f"period_id={period_id!r}), or {tool} on "
            f"single_period_case(problem, {period_id!r})."
        )
