"""Graph-accessor helpers for selecting, rendering, and exporting solved plots."""

from collections.abc import Callable
from html import escape
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

import pandas as pd

from ...analysis.graphs.service import get_output_graph_data
from ...domain.enums import GraphType
from .plotly import build_plotly_figure

PathLike = Union[str, Path]
GraphRecord = Dict[str, Any]
GraphData = Dict[str, GraphRecord]
HprGraphSelector = Callable[..., list[GraphRecord]]
# The graph type each plot method draws, by method name.
PLOT_METHOD_GRAPH_TYPES: dict[str, GraphType] = {
    "composite_curve": GraphType.CC,
    "shifted_composite_curve": GraphType.SCC,
    "balanced_composite_curve": GraphType.BCC,
    "grand_composite_curve": GraphType.GCC,
    "real_grand_composite_curve": GraphType.GCC_R,
    "exergetic_grand_composite_curve": GraphType.GCC_X,
    "grand_composite_curve_with_heat_pump": GraphType.GCC_HP,
    "net_load_profiles": GraphType.NLP,
    "net_load_profiles_with_heat_pump": GraphType.NLP_HP,
    "grand_composite_curve_with_refrigeration": GraphType.GCC_RFRG,
    "net_load_profiles_with_refrigeration": GraphType.NLP_RFRG,
    "grand_composite_curve_with_orc": GraphType.GCC_ORC,
    "net_load_profiles_with_orc": GraphType.NLP_ORC,
    "exergetic_net_load_profiles": GraphType.NLP_X,
    "total_site_profiles": GraphType.TSP,
    "site_utility_grand_composite_curve": GraphType.SUGCC,
    "energy_transfer_diagram": GraphType.ETD,
}
_PLOT_METHOD_BY_GRAPH_TYPE = {
    graph_type.value: method for method, graph_type in PLOT_METHOD_GRAPH_TYPES.items()
}

# How an exported HTML file loads plotly.js (plotly's ``include_plotlyjs``).
PlotlyJs = Literal[True, "cdn", "directory"]


def _graph_record(value: Any) -> GraphRecord:
    return value.model_dump() if hasattr(value, "model_dump") else dict(value)


class PlotAccessor:
    """Read-only graph inventory, selection, rendering, and export helpers."""

    def __init__(
        self, problem: Any, *, select_hpr_graphs: HprGraphSelector | None = None
    ) -> None:
        """Bind the accessor to one solved or solveable ``PinchProblem``.

        ``select_hpr_graphs(problem, *, target, mode, zone_name)`` returns the
        graphs of a validated HPR target; the application layer supplies it.
        """
        self._problem = problem
        self._select_hpr_graphs = select_hpr_graphs

    def catalog(self) -> pd.DataFrame:
        """Return a table describing the available graph outputs."""
        rows = []
        for graph_key, graph_set in self.data().items():
            graph_zone_name = graph_set.get("zone_name", graph_key)
            graph_zone_address = graph_set.get("zone_address", graph_zone_name)
            target_name = graph_set.get("name", graph_key)
            target_type = graph_set.get("target_type")
            for index, graph in enumerate(graph_set.get("graphs", [])):
                rows.append(
                    {
                        "Zone": graph_zone_name,
                        "Zone Address": graph_zone_address,
                        "Target": target_name,
                        "Target Type": target_type,
                        "Period ID": graph_set.get("period_id"),
                        "Graph Type": graph.get("type"),
                        "Plot Method": _PLOT_METHOD_BY_GRAPH_TYPE.get(
                            graph.get("type")
                        ),
                        "Graph Name": graph.get("name", f"Graph {index + 1}"),
                        "Index": index,
                    }
                )
        return pd.DataFrame(rows)

    def _plot_graph(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        graph_type: GraphType | None = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Select one graph and return either its figure or raw data."""
        graph_data = self._select_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=graph_type,
            index=index,
        )
        if return_graph_data:
            if show:
                raise ValueError(
                    "show=True is only supported when returning a Plotly figure."
                )
            return graph_data
        return self._build_graph_figure(graph_data, show=show)

    def _build_graph_figure(
        self,
        graph_data: GraphRecord,
        *,
        show: bool = False,
    ):
        """Build a Plotly figure from serialized graph data."""
        figure = build_plotly_figure(graph_data)
        if hasattr(figure, "show") and show:
            figure.show()
        return figure

    def _select_graph(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        graph_type: GraphType | None = None,
        index: int = 0,
    ) -> GraphRecord:
        """Return one graph from the filtered graph selection."""
        graphs = self._select_graphs(
            zone_name=zone_name, period_id=period_id, graph_type=graph_type
        )
        try:
            return graphs[index][1]
        except IndexError as exc:
            raise IndexError(
                f"Graph index {index} is out of range for the selected graphs."
            ) from exc

    def _all_periods_graphs(self) -> GraphData:
        """The graph sets of the last all-periods run, one per period and key."""
        return {
            f"{key} [{period_id}]": self._named_by_period(
                _graph_record(value), period_id
            )
            for period_id, output in self._problem._period_results.items()
            for key, value in (output.graphs or {}).items()
        }

    def _select_graphs(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        graph_type: GraphType | None = None,
    ) -> list[tuple[str, GraphRecord]]:
        """Return all graphs matching the optional zone, period and type filters."""
        if graph_type is not None and not isinstance(graph_type, GraphType):
            raise TypeError("graph_type must be a GraphType selected by a plot method.")
        selected_graph_type = graph_type.value if graph_type is not None else None
        runs = [self.data()]
        if period_id is not None:
            runs = self._runs_of_period(runs[0], period_id)

        zone_sets: GraphData = {}
        for graph_data in runs:
            matched = (
                graph_data
                if zone_name is None
                else self._matching_graph_sets(graph_data, str(zone_name))
            )
            zone_sets |= matched
            selected = []
            for graph_key, graph_set in matched.items():
                zone_identifier = graph_set.get("zone_address") or graph_set.get(
                    "zone_name", graph_key
                )
                period = _graph_key_period(graph_key)
                if period is not None:
                    # One label per period after an all-periods run (G-PRES-2).
                    zone_identifier = f"{zone_identifier} [{period}]"
                selected += [
                    (zone_identifier, graph)
                    for graph in graph_set.get("graphs", [])
                    if selected_graph_type in (None, graph.get("type"))
                ]
            if selected:
                return selected
        if zone_name is not None and not zone_sets:
            zones = dict.fromkeys(key for graph_data in runs for key in graph_data)
            raise KeyError(
                f"Unknown zone {zone_name!r}. Available zones: {', '.join(zones)}"
            )
        types = dict.fromkeys(
            str(graph.get("type"))
            for graph_set in zone_sets.values()
            for graph in graph_set.get("graphs", [])
        )
        raise ValueError(
            "No graphs matched the requested selection. Graphs there are: "
            f"{', '.join(types) or 'none'}."
        )

    def _runs_of_period(self, graph_data: GraphData, period_id: str) -> list[GraphData]:
        """The graph sets of one period: those of ``graph_data``, the run that
        is shown, then those of the last all-periods run, for what it lacks."""
        periods: dict[str, None] = {}
        runs = []
        for run in (graph_data, self._all_periods_graphs()):
            of_period = {}
            for key, graph_set in run.items():
                period = str(_graph_key_period(key) or graph_set.get("period_id"))
                periods[period] = None
                if period == period_id:
                    of_period[key] = graph_set
            if of_period:
                runs.append(of_period)
        if not runs:
            raise ValueError(
                f"No graphs for period {period_id!r}. Periods with graphs: "
                f"{', '.join(periods)}."
            )
        return runs

    def _matching_graph_sets(self, graph_sets: GraphData, selector: str) -> GraphData:
        """The graph sets that one ``zone_name`` names.

        Tried in turn: a graph key, a target's name, a zone, a zone followed by
        a target type, and a target type alone. A zone is named as in a target
        call: by its address, its address under the root, or its own name. An
        all-periods run keys each set ``"<key> [<period_id>]"``; there a
        selector ending in the same ``[<period_id>]``, or the period id alone,
        selects by the rest.
        """
        text = selector.strip()
        if text in graph_sets:
            return {text: graph_sets[text]}

        def pick(keep: Callable[[GraphRecord], bool]) -> GraphData:
            return {key: value for key, value in graph_sets.items() if keep(value)}

        periods = {key: _graph_key_period(key) for key in graph_sets}
        period = text if text in periods.values() else _graph_key_period(text)
        if period is not None and period in periods.values():
            graph_sets = {
                key: value
                for key, value in graph_sets.items()
                if periods[key] == period
            }
            if text == period:
                return graph_sets
            text = text[: -len(f" [{period}]")].strip()

        named = pick(lambda graph_set: graph_set.get("name") == text)
        if named:
            return named
        zone, _, kind = text.rpartition("/")
        for zone_name, target_type in ((text, None), (zone, kind)):
            addresses = self._zone_addresses(graph_sets, zone_name)
            matched = pick(
                lambda graph_set: (
                    graph_set.get("zone_address") in addresses
                    and target_type in (None, graph_set.get("target_type"))
                )
            )
            if matched:
                return matched
        return pick(lambda graph_set: graph_set.get("target_type") == text)

    def _zone_addresses(self, graph_sets: GraphData, name: str) -> list[str]:
        """The address of the zone that ``name`` fits, or none, looked for as a
        target call does among all zones of the case (else those with graphs).

        Raises ``ValueError`` when ``name`` fits several zones.
        """
        zones = {
            str(graph_set.get("zone_address")): graph_set.get("zone_name")
            for graph_set in graph_sets.values()
        }
        root = getattr(self._problem, "_master_zone", None)
        if root is not None:
            stack = [root]
            while stack:
                zone = stack.pop()
                zones[zone.address] = zone.name
                stack.extend(zone.subzones.values())
        for fits in (
            lambda address: address == name,
            lambda address: "/" in address and address.split("/", 1)[1] == name,
            lambda address: zones[address] == name,
        ):
            found = [address for address in zones if fits(address)]
            if len(found) > 1:
                raise ValueError(
                    f"Zone name {name!r} fits several zones; use one of: "
                    f"{', '.join(sorted(found))}."
                )
            if found:
                return found
        return []

    def data(self) -> GraphData:
        """Return the serialized graph data for the solved problem.

        When an all-periods run came last, its graphs are returned, one entry
        per period and graph set.
        """
        graph_data = self._graph_data()
        if graph_data is None:
            raise RuntimeError(
                "No graph data is available. Run a problem.target.<method>() "
                "workflow before requesting plots."
            )
        return graph_data

    def _graph_data(self) -> GraphData | None:
        """The graph data of :meth:`data`, ``None`` where no run left any."""
        graphs = getattr(self._problem._results, "graphs", None)
        if graphs is None or getattr(self._problem, "_last_run_all_periods", False):
            return self._all_periods_graphs() or None

        if graphs:
            records = {key: _graph_record(value) for key, value in graphs.items()}
        else:
            records = get_output_graph_data(self._problem._master_zone)
        root = getattr(self._problem, "_master_zone", None)
        if root is None or len(root.period_ids) < 2:
            return records
        return {
            key: self._named_by_period(record, record.get("period_id"))
            for key, record in records.items()
        }

    @staticmethod
    def _named_by_period(graph_set: GraphRecord, period_id: str) -> GraphRecord:
        """The graph set with its period at the end of each graph's name."""
        graphs = [
            {**graph, "name": f"{graph.get('name') or graph.get('type')} [{period_id}]"}
            for graph in graph_set.get("graphs", [])
        ]
        return {**graph_set, "graphs": graphs}

    def export(
        self,
        output_dir: PathLike,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        plot: Callable | None = None,
        include_plotlyjs: PlotlyJs = True,
    ) -> list[Path]:
        """Write selected graph outputs as standalone HTML files.

        ``include_plotlyjs`` is as for :meth:`export_gallery`.
        """
        _check_include_plotlyjs(include_plotlyjs)
        selected = self._select_graphs(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=self._graph_type_for_method(plot),
        )
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        written_paths = []
        for idx, (graph_zone_name, graph) in enumerate(selected, start=1):
            figure = self._build_graph_figure(graph)
            stem = _slugify(f"{graph_zone_name}_{graph.get('type', 'graph')}_{idx}")
            destination = output_path / f"{stem}.html"
            figure.write_html(destination, include_plotlyjs=include_plotlyjs)
            written_paths.append(destination)
        return written_paths

    def export_gallery(
        self,
        output_dir: PathLike,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        plot: Callable | None = None,
        index_name: str = "index.html",
        include_plotlyjs: PlotlyJs = True,
    ) -> Path:
        """Write selected graphs and a browsable HTML index to ``output_dir``.

        ``include_plotlyjs`` is how each file loads plotly.js: embedded
        (``True``, the default), from its CDN (``"cdn"``), or from one shared
        ``plotly.min.js`` written beside the files (``"directory"``).
        """
        _check_include_plotlyjs(include_plotlyjs)
        selected = self._select_graphs(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=self._graph_type_for_method(plot),
        )
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        links = []
        for idx, (graph_zone_name, graph) in enumerate(selected, start=1):
            figure = self._build_graph_figure(graph)
            graph_title = str(graph.get("name") or graph.get("type") or f"Graph {idx}")
            stem = _slugify(f"{graph_zone_name}_{graph.get('type', 'graph')}_{idx}")
            destination = output_path / f"{stem}.html"
            figure.write_html(destination, include_plotlyjs=include_plotlyjs)
            links.append((destination.name, graph_zone_name, graph_title))

        index_path = output_path / index_name
        index_path.write_text(_gallery_index_html(links), encoding="utf-8")
        return index_path

    def _graph_type_for_method(self, plot: Callable | None) -> GraphType | None:
        if plot is None:
            return None
        if not callable(plot):
            raise TypeError("plot must be one of the bound problem.plot methods.")
        owner = getattr(plot, "__self__", None)
        name = getattr(plot, "__name__", "")
        if not isinstance(owner, PlotAccessor) or owner._problem is not self._problem:
            raise ValueError(
                "plot must be a method bound to this problem.plot accessor."
            )
        try:
            return PLOT_METHOD_GRAPH_TYPES[name]
        except KeyError as exc:
            raise ValueError(f"Unsupported plot method {name!r}.") from exc

    def composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching Composite Curve figure or raw data."""
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.CC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def shifted_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching Shifted Composite Curve figure or raw data."""
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.SCC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def balanced_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching Balanced Composite Curve figure or raw data."""
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.BCC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def grand_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching Grand Composite Curve figure or raw data."""
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.GCC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def real_grand_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching real temperature GCC data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.GCC_R,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def exergetic_grand_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching exergetic GCC output or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.GCC_X,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def grand_composite_curve_with_heat_pump(
        self,
        *,
        target=None,
        zone_name=None,
        period_id=None,
        index=0,
        show=False,
        return_graph_data=False,
    ):
        """Render the selected heat-pump target without executing targeting."""
        return self._plot_hpr(
            target=target,
            mode="heat_pump",
            graph_type=GraphType.GCC_HP,
            zone_name=zone_name,
            period_id=period_id,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def net_load_profiles(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching net load profile data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.NLP,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def net_load_profiles_with_heat_pump(
        self,
        *,
        target=None,
        zone_name=None,
        period_id=None,
        index=0,
        show=False,
        return_graph_data=False,
    ):
        """Render the selected heat-pump target without executing targeting."""
        return self._plot_hpr(
            target=target,
            mode="heat_pump",
            graph_type=GraphType.NLP_HP,
            zone_name=zone_name,
            period_id=period_id,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def grand_composite_curve_with_refrigeration(
        self,
        *,
        target=None,
        zone_name=None,
        period_id=None,
        index=0,
        show=False,
        return_graph_data=False,
    ):
        """Render the selected refrigeration grand composite curve."""
        return self._plot_hpr(
            target=target,
            mode="refrigeration",
            graph_type=GraphType.GCC_RFRG,
            zone_name=zone_name,
            period_id=period_id,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def net_load_profiles_with_refrigeration(
        self,
        *,
        target=None,
        zone_name=None,
        period_id=None,
        index=0,
        show=False,
        return_graph_data=False,
    ):
        """Render the selected refrigeration net load profiles."""
        return self._plot_hpr(
            target=target,
            mode="refrigeration",
            graph_type=GraphType.NLP_RFRG,
            zone_name=zone_name,
            period_id=period_id,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def _plot_hpr(
        self,
        *,
        target,
        mode,
        graph_type,
        zone_name,
        period_id,
        index,
        show,
        return_graph_data,
    ):
        if self._select_hpr_graphs is None:
            raise RuntimeError("HPR plots need an accessor bound to a PinchProblem.")
        if zone_name is not None:
            # A name that fits no zone may still be a target's or a period's.
            addresses = self._zone_addresses({}, str(zone_name).strip())
            zone_name = addresses[0] if len(addresses) == 1 else zone_name
        graphs = [
            g
            for g in self._select_hpr_graphs(
                self._problem,
                target=target,
                mode=mode,
                zone_name=zone_name,
                period_id=period_id,
            )
            if g["type"] == graph_type.value
        ]
        if not graphs:
            raise ValueError("No graphs matched the selected HPR target.")
        try:
            graph = graphs[index]
        except IndexError as exc:
            raise IndexError(
                f"Graph index {index} is out of range for the selected graphs."
            ) from exc
        if return_graph_data:
            if show:
                raise ValueError("show=True requires a Plotly figure.")
            return graph
        return self._build_graph_figure(graph, show=show)

    def grand_composite_curve_with_orc(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the GCC before and after the ORC evaporators.

        Needs a solved ``problem.target.carnot_orc`` or
        ``problem.target.organic_rankine_cycle`` result.
        """
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.GCC_ORC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def net_load_profiles_with_orc(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the process net loads with the ORC evaporators as a sink.

        Needs a solved ``problem.target.carnot_orc`` or
        ``problem.target.organic_rankine_cycle`` result.
        """
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.NLP_ORC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def exergetic_net_load_profiles(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching exergetic NLP data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.NLP_X,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def total_site_profiles(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching Total Site profiles data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.TSP,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def site_utility_grand_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching site-utility GCC data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.SUGCC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def energy_transfer_diagram(
        self,
        *,
        zone_name: Optional[str] = None,
        period_id: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching energy-transfer diagram data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            period_id=period_id,
            graph_type=GraphType.ETD,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )


def _graph_key_period(graph_key: str) -> str | None:
    """The period id of an all-periods graph key, ``"<key> [<period_id>]"``."""
    key = str(graph_key)
    if not key.endswith("]") or " [" not in key:
        return None
    return key[key.rindex(" [") + 2 : -1] or None


def _check_include_plotlyjs(include_plotlyjs: Any) -> None:
    if include_plotlyjs is not True and include_plotlyjs not in ("cdn", "directory"):
        raise ValueError(
            "include_plotlyjs must be True, 'cdn' or 'directory'; "
            f"got {include_plotlyjs!r}."
        )


def _slugify(value: str) -> str:
    """Convert a graph-derived label into a filesystem-friendly HTML stem."""
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in value)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "graph"


def _gallery_index_html(links: list[tuple[str, str, str]]) -> str:
    """Return a small static graph-gallery index page."""
    items = "\n".join(
        "<li>"
        f'<a href="{escape(filename)}">{escape(title)}</a>'
        f" <span>{escape(zone)}</span>"
        "</li>"
        for filename, zone, title in links
    )
    if not items:
        items = "<li>No graphs matched the requested selection.</li>"
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        "  <title>OpenPinch Graph Gallery</title>\n"
        "  <style>"
        "body{font-family:system-ui,sans-serif;margin:2rem;line-height:1.5}"
        "span{color:#666;margin-left:.5rem}"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        "  <h1>OpenPinch Graph Gallery</h1>\n"
        f"  <ul>{items}</ul>\n"
        "</body>\n"
        "</html>\n"
    )
